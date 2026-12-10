//! The canonical MIR optimization pipeline.
//!
//! Every consumer (the C driver, the explorer, and the runtime) runs this
//! function instead of assembling its own pass list, so a new pass or a
//! changed order reaches all of them at once.

use crate::ir::Module;
use crate::pass::PassManager;
use crate::passes;

/// Optimization selector shared by every consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// `-O0` (default): no optimization, best debug fidelity.
    #[default]
    None,
    /// `-O1`/`-O2`/`-O3`/`-Og`/`-Ofast`/bare `-O`: optimized.
    Speed,
    /// `-Os`/`-Oz`: optimize for size.
    Size,
}

impl OptLevel {
    /// Cranelift `opt_level` setting value.
    pub fn flag(self) -> &'static str {
        match self {
            OptLevel::None => "none",
            OptLevel::Speed => "speed",
            OptLevel::Size => "speed_and_size",
        }
    }

    /// Whether any MIR optimization runs at this level.
    pub fn optimize(self) -> bool {
        self != OptLevel::None
    }

    /// Parse Godbolt-style values: `0`, `1`, `2`, `3`, `s`, `z`, `fast`.
    pub fn from_str(value: &str) -> OptLevel {
        match value.trim() {
            "1" | "2" | "3" | "fast" => OptLevel::Speed,
            "s" | "z" | "size" => OptLevel::Size,
            _ => OptLevel::None,
        }
    }
}

/// Pipeline configuration knobs. `vectorize` gates the passes that
/// mint `Ty::Vector` values (`LoopVec`, `Slp`): a backend without
/// vector codegen must not receive vector-typed IR. Native x86-64
/// selects them (see [`OptConfig::native_with_vectors`]); the other
/// native targets still reject them.
#[derive(Clone, Copy)]
pub struct OptConfig {
    pub vectorize: bool,
    /// Wide-integer legalization threshold: integers wider than this
    /// lower to `Ty::WideInt` limb operations. Backends whose widest
    /// integer register is 64 bits pass [`crate::ty::LIMB_BITS`].
    pub max_scalar_int_bits: u32,
    /// Recognize copy loops and replace them with `memcpy` calls.
    /// Off where a libc memcpy cannot be assumed to exist
    /// (freestanding/kernel targets, shader backends): introducing
    /// the call is a link-time dependency the source did not have.
    pub memcpy_idiom: bool,
}

impl Default for OptConfig {
    fn default() -> OptConfig {
        OptConfig {
            vectorize: true,
            max_scalar_int_bits: crate::ty::MAX_SCALAR_INT_BITS,
            memcpy_idiom: true,
        }
    }
}

impl OptConfig {
    /// Configuration for the native machine-code backend on targets
    /// without vector instruction selection (aarch64, ppc64): no
    /// vectors, and `i128` legalized to limbs.
    pub fn native() -> OptConfig {
        OptConfig {
            vectorize: false,
            max_scalar_int_bits: crate::ty::LIMB_BITS,
            memcpy_idiom: true,
        }
    }

    /// Native x86-64: instruction selection lowers the 128-bit shapes
    /// both vectorizers produce, so they stay enabled. `i128` still
    /// legalizes to limbs.
    pub fn native_with_vectors() -> OptConfig {
        OptConfig { vectorize: true, ..OptConfig::native() }
    }
}

pub fn optimize(module: &mut Module, level: OptLevel) -> Vec<(&'static str, bool)> {
    optimize_with(module, level, OptConfig::default())
}

/// Run the canonical MIR optimization pipeline at `level`.
///
/// Legalization is not an optimization. `_Float16` becomes 16-bit
/// integers plus runtime calls first (no backend lowers binary16
/// arithmetic), then wide-integer legalization runs: the backend only
/// lowers scalars, so both run at every level, before any pass that
/// assumes a register-sized `Ty::Int`.
pub fn optimize_with(module: &mut Module, level: OptLevel, cfg: OptConfig) -> Vec<(&'static str, bool)> {
    let mut report = PassManager::new()
        .add_module_pass(passes::LegalizeFloat16)
        .add_module_pass(passes::LegalizeWideInts::with_max_scalar_bits(cfg.max_scalar_int_bits))
        .run(module);
    if !level.optimize() {
        return report;
    }
    let mut module_passes = PassManager::new()
        .add_module_pass(passes::Inline::small())
        // Before LoopVec (in the function pipeline) claims copy
        // loops for vectorization, and before LowerLibcMemory so
        // constant-length results can still become `Memcpy` insts.
        .add_module_pass(passes::LoopIdiom { enabled: cfg.memcpy_idiom })
        .add_module_pass(passes::LowerLibcMemory)
        .add_module_pass(passes::GlobalConstProp)
        .add_module_pass(passes::MergeReadOnlyGlobals)
        .add_module_pass(passes::DeadModuleItems);
    report.extend(module_passes.run(module));
    report.extend(function_pipeline(cfg).run(module));
    // Function passes turn aggregate loads and stores into copies, so
    // give module-level propagation another look at the settled IR. A
    // copied read-only global can then expose its field initializers.
    for _ in 0..3 {
        let mut globals = PassManager::new().add_module_pass(passes::GlobalConstProp).add_module_pass(passes::DeadModuleItems);
        let module_report = globals.run(module);
        let changed = module_report.iter().any(|(_, changed)| *changed);
        report.extend(module_report);
        if !changed {
            break;
        }
        report.extend(function_pipeline(cfg).run(module));
    }
    // Function passes can orphan the last reference to an internal
    // object (a load that `GlobalConstProp` replaced, a call `Inline`
    // removed), so sweep module liveness once more after they settle.
    let mut settle = PassManager::new().add_module_pass(passes::DeadModuleItems);
    report.extend(settle.run(module));
    // Loop rotation and strength reduction run last, after the
    // rerun loop above has settled: both reshape counted loops
    // (bottom-tested headers, pointer-phi addresses) in ways the
    // vectorizer's analysis cannot recognize, so running them
    // inside the rerun loop would block LoopVec from ever firing
    // on loops it did not reach in an earlier iteration.
    let mut late = PassManager::new()
        .add_func_pass(passes::RotateLoops)
        .add_func_pass(passes::StrengthReduce)
        // Rotation/strength-reduce clone exit-only arithmetic into
        // loop bodies; sink those computations onto the exit edge.
        .add_func_pass(passes::SinkBranchArgs)
        .add_func_pass(passes::DeadCodeElim);
    report.extend(late.run(module));
    let mut settle = PassManager::new().add_module_pass(passes::DeadModuleItems);
    report.extend(settle.run(module));
    report
}

fn function_pipeline(cfg: OptConfig) -> PassManager {
    let pm = PassManager::new();
    // Conditional members break the builder chain, so the two shapes
    // are spelled out: vectorize adds LoopVec and Slp.
    if cfg.vectorize {
        // LICM first: hoisting invariant address roots (global
        // addresses defined in the body) into the preheader is what
        // lets LoopVec's affine analysis recognize the accesses.
        pm.add_func_pass(passes::InsertPreheaders)
            .add_func_pass(passes::Licm)
            .add_func_pass(passes::LoopVec)
            .add_func_pass(passes::Sroa)
            .add_func_pass(passes::Mem2Reg)
            .add_func_pass(passes::ConstFold)
            .add_func_pass(passes::Sccp)
            .add_func_pass(passes::LoopUnroll)
            .add_func_pass(passes::ForwardAggregateCopy)
            .add_func_pass(passes::DeadStoreElim)
            .add_func_pass(passes::LoadStoreForward)
            .add_func_pass(passes::InstCombine)
            .add_func_pass(passes::Slp)
            .add_func_pass(passes::ConstMerge)
            .add_func_pass(passes::Cse)
            .add_func_pass(passes::Licm)
            .add_func_pass(passes::SimplifyCfg)
            .add_func_pass(passes::DeadCodeElim)
    } else {
        pm.add_func_pass(passes::InsertPreheaders)
            .add_func_pass(passes::Sroa)
            .add_func_pass(passes::Mem2Reg)
            .add_func_pass(passes::ConstFold)
            .add_func_pass(passes::Sccp)
            .add_func_pass(passes::LoopUnroll)
            .add_func_pass(passes::ForwardAggregateCopy)
            .add_func_pass(passes::DeadStoreElim)
            .add_func_pass(passes::LoadStoreForward)
            .add_func_pass(passes::InstCombine)
            .add_func_pass(passes::ConstMerge)
            .add_func_pass(passes::Cse)
            .add_func_pass(passes::Licm)
            .add_func_pass(passes::SimplifyCfg)
            .add_func_pass(passes::DeadCodeElim)
    }
}

#[cfg(test)]
mod tests;

