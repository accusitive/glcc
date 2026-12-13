#![feature(rustc_private)]
// tidy-alphabetical-start
#![allow(rustc::diagnostic_outside_of_impl)]
#![allow(rustc::untranslatable_diagnostic)]
// tidy-alphabetical-end
#![warn(rust_2018_idioms)]
#![warn(unused_lifetimes)]

//! `rustc_codegen_glcc`: rustc codegen backend on glcc MIR.
//!
//! The backend translates rustc's (monomorphized) MIR directly to
//! [`glcc_mir`], runs glcc's optimizer/verifier, and emits the object
//! with glcc's native backend (`glcc_backend::NativeBackend`), in the
//! same spirit as `rustc_codegen_cranelift` lowering to Cranelift CLIF.
//!
//! Unlike rustc_codegen_cranelift this does not implement
//! `rustc_codegen_ssa`'s builder traits (`BuilderMethods` and friends);
//! it implements only [`CodegenBackend`] and walks rustc MIR itself
//! (see `mir.rs`). That keeps the surface small while the supported
//! subset grows: every rustc local becomes a memory slot in glcc MIR
//! (the `-O0` discipline glcc's C frontend already uses), and
//! `glcc_mir::optimize` (Mem2Reg etc.) cleans up afterwards.

extern crate rustc_abi;
extern crate rustc_type_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_index;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_middle;
extern crate rustc_symbol_mangling;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_target;

#[allow(unused_extern_crates)]
extern crate rustc_driver;

use std::any::Any;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, ModuleKind};
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutputFilenames, OutputType};
use rustc_session::{CodegenBackendInit, EarlySession, Session};

mod ctx;
mod mir;
mod ty;

pub use ctx::Ctx;
pub(crate) use mir::translate_crate;

struct GlccCodegenBackend;

impl CodegenBackend for GlccCodegenBackend {
    fn name(&self) -> &'static str {
        "glcc"
    }

    fn init(&mut self, _sess: &EarlySession) -> CodegenBackendInit {
        Default::default()
    }

    fn target_config(&self, sess: &EarlySession) -> rustc_codegen_ssa::TargetConfig {
        let features: rustc_data_structures::unord::UnordSet<rustc_span::Symbol> = match sess.target.arch {
            rustc_target::spec::Arch::X86_64 => ["fxsr", "sse", "sse2"]
                .into_iter()
                .map(rustc_span::Symbol::intern)
                .collect(),
            rustc_target::spec::Arch::AArch64 => [rustc_span::sym::neon].into_iter().collect(),
            _ => Default::default(),
        };
        rustc_codegen_ssa::TargetConfig {
            internal_target_features: features,
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn target_cpu(&self, sess: &Session) -> String {
        sess.opts.cg.target_cpu.clone().unwrap_or_else(|| sess.target.cpu.to_string())
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        tcx.dcx().abort_if_errors();

        // Only x86_64/aarch64/riscv64 Linux targets have a glcc native
        // backend; refuse everything else up front with a clear error
        // instead of failing deep inside translation.
        let target = &tcx.sess.target;
        let glcc_target = match (&target.arch, &target.os) {
            (rustc_target::spec::Arch::X86_64, rustc_target::spec::Os::Linux) => {
                glcc_backend::Target::X86_64
            }
            (rustc_target::spec::Arch::AArch64, rustc_target::spec::Os::Linux) => {
                glcc_backend::Target::AARCH64
            }
            (rustc_target::spec::Arch::RiscV64, rustc_target::spec::Os::Linux) => {
                glcc_backend::Target::RISCV64
            }
            _ => tcx.dcx().fatal(format!(
                "rustc_codegen_glcc: unsupported target `{}` (x86_64/aarch64/riscv64 Linux only)",
                target.llvm_target
            )),
        };

        // Incremental/caching and LTO are not implemented (like
        // rustc_codegen_cranelift, which warns and carries on); the
        // object we emit is fully general otherwise.
        if tcx.sess.lto() != rustc_session::config::Lto::No
            && tcx.sess.lto() != rustc_session::config::Lto::ThinLocal
        {
            tcx.dcx().warn("rustc_codegen_glcc: LTO is not supported; ignoring `-Clto`");
        }

        let outputs = tcx.output_filenames(());
        let obj_path = outputs.temp_path_for_cgu(OutputType::Object, "glcc");

        let module = translate_crate(tcx);

        let mut opts = glcc_backend::EmitOptions::new(glcc_target);
        // Like cg_cl, always emit PIC: executables here are PIE by
        // default and our objects carry absolute data relocations
        // (vtables, statics) that only link as PIC.
        opts.pic = true;
        opts.debug = tcx.sess.opts.debuginfo != rustc_session::config::DebugInfo::None;
        opts.opt_level = match tcx.sess.opts.optimize {
            rustc_session::config::OptLevel::No => glcc_mir::OptLevel::None,
            rustc_session::config::OptLevel::Less => glcc_mir::OptLevel::One,
            rustc_session::config::OptLevel::More => glcc_mir::OptLevel::Speed,
            rustc_session::config::OptLevel::Aggressive => glcc_mir::OptLevel::Aggressive,
            rustc_session::config::OptLevel::Size => glcc_mir::OptLevel::Size,
            rustc_session::config::OptLevel::SizeMin => glcc_mir::OptLevel::MinSize,
        };

        // The native backend panics (rather than returning Err) on
        // shapes it does not support yet (e.g. i128 returns);
        // convert those into a clean fatal instead of an ICE.
        let emitted = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            glcc_backend::MirBackend::emit(&glcc_backend::NativeBackend::new(), &module, &opts)
        })) {
            Ok(Ok(e)) => e,
            Ok(Err(e)) => tcx.dcx().fatal(format!("rustc_codegen_glcc: backend failed: {e}")),
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                tcx.dcx().fatal(format!("rustc_codegen_glcc: backend failed: {msg}"))
            }
        };
        if let Some(parent) = obj_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&obj_path, &emitted.object) {
            tcx.dcx().fatal(format!("rustc_codegen_glcc: writing {} failed: {e}", obj_path.display()));
        }

        // `CompiledModules` is what the default `link` (in the trait)
        // consumes: one object for the whole crate (codegen-unit
        // partitioning is ignored for now; see docs).
        let compiled = CompiledModule {
            name: "glcc".to_string(),
            kind: ModuleKind::Regular,
            object: Some(obj_path),
            global_asm_object: None,
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
        };
        Box::new(CompiledModules { modules: vec![compiled], allocator_module: None })
            as Box<dyn Any>
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        _sess: &Session,
        _incr_comp_session: Option<&rustc_session::IncrCompSession>,
        _outputs: &OutputFilenames,
        _crate_info: &rustc_codegen_ssa::CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let compiled = ongoing_codegen.downcast::<CompiledModules>().unwrap();
        (*compiled, WorkProductMap::default())
    }
}

/// Entrypoint for a hot-plugged rustc codegen backend.
#[no_mangle]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(GlccCodegenBackend)
}
