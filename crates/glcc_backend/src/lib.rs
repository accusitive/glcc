//! The backend interface: glcc MIR in, an object file out.
//!
//! [`glcc_mir`] is the contract between language frontends and
//! machine-code generators. This crate defines the smallest stable
//! surface a machine-code backend implements — [`MirBackend`] — plus the
//! options and result types it speaks in and a [`Registry`] the driver
//! uses to select one by name. Backends live behind the trait, so the
//! driver never matches on a backend enum and a new code generator needs
//! no driver changes.
//!
//! # What a backend must do
//!
//! Given a verified [`Module`] and [`EmitOptions`], [`MirBackend::emit`]
//! must:
//!
//! - lower every function, global, and declaration the module defines,
//!   with the linkage and symbol names MIR asks for (the object is
//!   linked by the host toolchain, like any compiler's output);
//! - implement the calling convention and data model of
//!   [`EmitOptions::target`] — MIR signatures are already classified
//!   into frontend types, but argument placement, aggregate passing,
//!   `va_list`, and long-double representation are the backend's job;
//! - return the complete object image in [`Emitted::object`], plus any
//!   GAS/AT&T text the backend generated outside the object pipeline in
//!   [`Emitted::asm`] (empty when there is none);
//! - report a target or feature it does not implement as a
//!   [`BackendError`], and keep [`MirBackend::supports`] in agreement
//!   with [`emit`](MirBackend::emit)'s target checks so callers can
//!   choose a backend before lowering;
//! - be stateless across calls and safe to share: implementations are
//!   `Send + Sync` and `emit` takes `&self`. Backends that cache data
//!   must synchronize it internally.
//!
//! Panics are bugs, not diagnostics: malformed MIR already failed
//! [`glcc_mir::verify`] before reaching a backend, and an unsupported
//! construct should come back as `Err`. (The in-tree adapters mirror the
//! historical driver behavior and panic on impossible internal states;
//! that is a compatibility detail, not part of the contract.)
//!
//! # What MIR guarantees
//!
//! A module passed to a backend:
//!
//! - has passed [`glcc_mir::verify`] (both lowering paths verify after
//!   optimization). Values are typed SSA, blocks end in exactly one
//!   terminator, and block parameters match their predecessors' branch
//!   arguments;
//! - carries `glcc_mir::Ty` values with C layout already baked in at
//!   lowering time. Sizes, alignments, field offsets, and integer
//!   widths are final; the backend does not consult the frontend's
//!   `Target` for layout;
//! - may contain aggregates as first-class SSA values (`Alloca`,
//!   `InsertValue`/`ExtractValue`, aggregate loads/stores/calls). A
//!   backend may lower them however it likes; the in-tree Cranelift
//!   adapter's convention is that every aggregate value is the address
//!   of a stack slot;
//! - may be optimized or not. `-O0` modules are valid input; call
//!   [`glcc_mir::optimize`](fn@glcc_mir::optimize) beforehand if the
//!   backend wants the shared pass pipeline rather than relying on its
//!   own;
//! - may carry debug metadata ([`Module::files`], per-instruction
//!   locations, function/global debug records). Ignoring it is legal;
//!   honoring it is requested by [`EmitOptions::debug`];
//! - may use EH (`Function::personality`, landing pads, `invoke`) and
//!   module constructors ([`Module::init_funcs`]). A backend that does
//!   not implement them must reject such modules (as the native adapter
//!   does for EH) rather than silently dropping them.
//!
//! MIR is language-agnostic: the C and C++ frontends both lower to it, so a
//! backend must not assume C-specific semantics beyond what the IR itself
//! states.
//!
//! # Adding a backend
//!
//! Implement the trait, register the value, done. [`template`] is a
//! complete worked example: a deliberately simple stack-slot backend
//! that emits x86-64 text, assembles it with `glasm`, and returns an
//! ELF object. Start there when the skeleton below is too abstract.
//!
//! ```ignore
//! struct MyBackend;
//!
//! impl MirBackend for MyBackend {
//!     fn name(&self) -> &'static str { "my-backend" }
//!     fn supports(&self, target: &Target) -> bool { matches!(target.arch, Arch::X86_64) }
//!     fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
//!         let object = my_codegen::translate(module, options.target)?;
//!         Ok(Emitted::new(object, String::new()))
//!     }
//! }
//!
//! let mut registry = Registry::new();
//! registry.register(&MyBackend);
//! ```
//!
//! Registration order is preference order: [`Registry::default_for`]
//! picks the first backend that supports the target.
//!
//! # Consumers that are not backends
//!
//! Not every MIR consumer produces linkable objects. `glcc_prism` lowers
//! MIR to shader programs, and the explorer consumes it directly; those
//! are not [`MirBackend`]s and should not be forced into an object-shaped
//! interface. This crate is specifically the "MIR → object bytes"
//! contract.
//!
//! # Feature flags
//!
//! The adapters are optional and independent:
//!
//! - `native` (default): [`NativeBackend`], the in-repo machine-code
//!   backend (`glcc_codegen`);
//! - `wasm` (default): [`WasmBackend`], MIR → WebAssembly binary
//!   module (`src/wasm.rs`);
//! - `inline-asm` (default): forwarded to the native backend; without
//!   it, MIR containing inline asm is rejected and the assembler
//!   instruction tables are not linked (see `glcc_codegen`);
//! - `cranelift`: [`CraneliftBackend`], the production backend
//!   (`glcc_lower_cl` + `glcc_dwarf`);
//! - `template`: [`TemplateBackend`], the integer-only reference backend
//!   that doubles as the worked example in `template.rs`.
//!
//! Enabling both makes both available; `Registry::with_builtins`
//! registers Cranelift first so it is the default where supported, and
//! the template backend last so it only becomes the default when no
//! other registered backend handles the target.

#![deny(missing_docs)]

mod registry;
mod support;

#[cfg(feature = "cranelift")]
pub mod cranelift;
#[cfg(feature = "native")]
pub mod native;
#[cfg(feature = "template")]
pub mod template;
#[cfg(test)]
mod tests;
#[cfg(feature = "wasm")]
pub mod wasm;
#[cfg(feature = "cranelift")]
pub mod winunwind;

#[cfg(feature = "cranelift")]
pub use cranelift::CraneliftBackend;
#[cfg(feature = "native")]
pub use native::NativeBackend;
#[cfg(feature = "template")]
pub use template::TemplateBackend;
#[cfg(feature = "wasm")]
pub use wasm::WasmBackend;

pub use glcc_frontend::target::Target;
pub use glcc_mir::{Module, OptLevel};
pub use registry::Registry;

/// The result of a backend's [`emit`](MirBackend::emit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Emitted {
    /// The complete object file image (ELF or COFF, per the target).
    pub object: Vec<u8>,
    /// Backend-generated assembler text (GAS/AT&T), to be appended after
    /// the translation unit's own file-scope assembly and assembled by
    /// the driver. Empty when the backend emits everything through the
    /// object pipeline, which is the common case.
    pub asm: String,
}

impl Emitted {
    /// Build a result from an object image and optional out-of-line
    /// assembler text.
    pub fn new(object: Vec<u8>, asm: String) -> Self {
        Emitted { object, asm }
    }
}

/// A backend failure, already phrased for the user.
///
/// The driver renders it as `glcc: error: <backend>: <message>`, so the
/// message should start with a lowercase clause and omit that prefix.
pub type BackendError = String;

/// Everything a backend needs besides the module itself.
///
/// Construct with [`EmitOptions::new`] (or `Default` for the host
/// target) and override fields as needed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitOptions {
    /// Machine target: instruction set, OS/ABI family, and toolchain
    /// flavor. The same value the frontend used to lay out types.
    pub target: Target,
    /// Emit DWARF (`.debug_*`) and other debug-only metadata.
    pub debug: bool,
    /// Emit position-independent code. Backends without a PIC mode may
    /// ignore this, but must document that they do.
    pub pic: bool,
    /// `-mcmodel=kernel`: address globals with 32-bit sign-extended
    /// absolute relocations, as GCC does for the Linux kernel. Early
    /// boot code runs relocated before the kernel virtual mapping is
    /// installed, so RIP-relative addresses would be physical there.
    pub kernel_code_model: bool,
    /// RISC-V soft-float ABI objects (`-mabi=lp64`): the native
    /// backend emits EF_RISCV_FLOAT_ABI_SOFT objects so they link
    /// against the kernel's soft-float vdso. Other backends ignore
    /// this today (their RISC-V ABIs are LP64D).
    pub riscv_soft_float: bool,
    /// AArch64 soft-float variadic ABI (`-mabi=lp64`, the Linux
    /// kernel build): variadic FP arguments pass in GP registers.
    /// Only the native backend reads it today.
    pub aarch64_soft_float: bool,
    /// Optimization level. MIR passed to the backend is already
    /// optimized by the driver's pipeline; this selects the backend's
    /// own machine-level tuning where it has any.
    pub opt_level: OptLevel,
    /// Wasm only: import `env.memory` instead of defining linear
    /// memory, for linking separately compiled modules that share
    /// one memory (the host instantiates a defining module first
    /// and hands its memory export to the importers).
    pub wasm_import_memory: bool,
    /// Wasm only: import `env.__stack_pointer` (and the heap
    /// cursor / free-list head globals when the allocator helpers
    /// are present) instead of defining them, so linked modules
    /// share one stack and one heap. Requires the defining module
    /// to export them (it does when it defines them).
    pub wasm_import_globals: bool,
    /// Wasm only: import `env.table` instead of defining the
    /// function table (shared-table linking; indirect calls in
    /// any linked module then dispatch through the one table).
    pub wasm_import_table: bool,
    /// Wasm only: byte offset where this module's data layout
    /// starts in linear memory (0 = the default 1024). Linked
    /// modules sharing memory must use disjoint bases that also
    /// do not collide with the defining module's stack/heap
    /// growth region.
    pub wasm_data_base: u64,
    /// The translation unit's file-scope assembler text (top-level
    /// `asm(...)` statements and, on backends without in-place naked
    /// functions, naked function bodies). Empty unless the backend's
    /// [`MirBackend::takes_asm_prefix`] is true.
    pub asm_text: String,
}

impl EmitOptions {
    /// Options for `target` with debug and PIC off and no machine-level
    /// optimization, matching the driver's defaults.
    pub const fn new(target: Target) -> Self {
        EmitOptions {
            target,
            debug: false,
            pic: false,
            kernel_code_model: false,
            riscv_soft_float: false,
            aarch64_soft_float: false,
            opt_level: OptLevel::None,
            wasm_import_memory: false,
            wasm_import_globals: false,
            wasm_import_table: false,
            wasm_data_base: 0,
            asm_text: String::new(),
        }
    }
}

impl Default for EmitOptions {
    fn default() -> Self {
        EmitOptions::new(Target::native())
    }
}

/// A machine-code backend: one implementation of "MIR → object file".
///
/// The trait is object-safe so a [`Registry`] can hold any mix of
/// backends and the driver can select one at run time.
pub trait MirBackend: Send + Sync {
    /// Stable name used by `-fbackend=` and [`Registry::find`], e.g.
    /// `"native"` or `"cranelift"`.
    fn name(&self) -> &'static str;

    /// Whether this backend can emit an object for `target`. This is the
    /// pre-flight check for backend selection; [`emit`](Self::emit) must
    /// reject the same targets with an error.
    fn supports(&self, target: &Target) -> bool;

    /// Lower `module` to an object file.
    ///
    /// `module` is expected to be verified (see the crate docs); a
    /// backend reports constructs it cannot represent as an error rather
    /// than producing a broken object.
    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError>;

    /// Whether this backend consumes the translation unit's file-scope
    /// assembler text (naked/file-scope `asm`), delivered in
    /// [`EmitOptions::asm_text`].
    ///
    /// Consumers are responsible for the text's fate: Cranelift carries
    /// it in front of the [`Emitted::asm`] it returns (its lowering
    /// cannot express raw text, so the driver assembles that as a
    /// sidecar object), while the native backend assembles it in
    /// process and merges it into the object itself, returning empty
    /// `Emitted::asm`. Backends that leave this `false` get empty
    /// `asm_text`, and the driver keeps the text on its separate `.s`
    /// path in front of their `Emitted::asm`.
    fn takes_asm_prefix(&self) -> bool {
        false
    }
}
