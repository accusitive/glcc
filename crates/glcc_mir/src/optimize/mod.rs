//! The canonical MIR optimization pipeline.
//!
//! Every consumer (the C driver, the explorer, and the runtime) runs this
//! function instead of assembling its own pass list, so a new pass or a
//! changed order reaches all of them at once.

use crate::ir::Module;
use crate::pass::PassManager;
use crate::passes;

/// Optimization selector shared by every consumer.
///
/// The levels differ in which code-growing passes run and how large
/// the inlining budget is, not just in the backend flag:
///
/// - `-O1`: shrinking passes only -- no unrolling, no vectorizing.
/// - `-O2`: full speed pipeline at the default budgets.
/// - `-O3`/`-Ofast`: `-O2` with larger inlining/unrolling budgets.
/// - `-Os`/`-Oz`: shrinking passes plus a tight inlining budget; no
///   unrolling, vectorizing, or loop rotation, so the output stays
///   smaller than the speed levels'.
///
/// `-Og` maps to `One` and bare `-O` to `One`, matching GCC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// `-O0` (default): correctness folding only (see
    /// `optimize_with`), best debug fidelity.
    #[default]
    None,
    /// `-O1`/`-Og`/bare `-O`: cheap optimization, no code growth.
    One,
    /// `-O2`: optimized for speed.
    Speed,
    /// `-O3`/`-Ofast`: optimized for speed, aggressively.
    Aggressive,
    /// `-Os`: optimized for size.
    Size,
    /// `-Oz`: optimized aggressively for size.
    MinSize,
}

impl OptLevel {
    /// Cranelift `opt_level` setting value. Cranelift has only three
    /// levels, so the finer MIR distinctions collapse onto them.
    pub fn flag(self) -> &'static str {
        match self {
            OptLevel::None => "none",
            OptLevel::One | OptLevel::Speed | OptLevel::Aggressive => "speed",
            OptLevel::Size | OptLevel::MinSize => "speed_and_size",
        }
    }

    /// Whether any MIR optimization runs at this level.
    pub fn optimize(self) -> bool {
        self != OptLevel::None
    }

    /// Whether this level targets size rather than speed. Backends
    /// use it for layout choices the MIR pipeline does not make,
    /// such as dropping function/loop alignment padding.
    pub fn is_size(self) -> bool {
        matches!(self, OptLevel::Size | OptLevel::MinSize)
    }

    /// Whether vectorizing passes may run (subject to the backend
    /// capability in [`OptConfig::vectorize`]).
    fn vectorizes(self) -> bool {
        matches!(self, OptLevel::Speed | OptLevel::Aggressive)
    }

    /// `(max trip count, max loop instructions)` for full unrolling,
    /// or `None` where unrolling is off.
    fn unroll_limits(self) -> Option<(usize, usize)> {
        match self {
            OptLevel::Speed => Some((8, 64)),
            OptLevel::Aggressive => Some((16, 128)),
            _ => None,
        }
    }

    /// Whether loop rotation may run; it duplicates the exit test.
    fn rotates(self) -> bool {
        matches!(self, OptLevel::One | OptLevel::Speed | OptLevel::Aggressive)
    }

    /// Inlining budgets for this level.
    fn inline(self) -> passes::Inline {
        match self {
            OptLevel::One => passes::Inline::one(),
            OptLevel::Speed => passes::Inline::small(),
            OptLevel::Aggressive => passes::Inline::large(),
            OptLevel::Size => passes::Inline::size(),
            OptLevel::MinSize => passes::Inline::min_size(),
            OptLevel::None => passes::Inline::inline_only(),
        }
    }
}

impl core::str::FromStr for OptLevel {
    type Err = ();

    /// Parse Godbolt-style values: `0`, `1`, `2`, `3`, `s`, `z`,
    /// `g`, `fast`. Unrecognized values parse as `None`.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(match value.trim() {
            "1" | "g" => OptLevel::One,
            "2" => OptLevel::Speed,
            "3" | "fast" => OptLevel::Aggressive,
            "s" | "size" => OptLevel::Size,
            "z" => OptLevel::MinSize,
            _ => OptLevel::None,
        })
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
    /// Permit floating-point reassociation (vectorized FP
    /// reductions change last-ulp results): `-ffast-math`. `-O3`
    /// (`Aggressive`) implies it in the pipeline regardless.
    pub fp_reassociate: bool,
    /// Recognize copy loops and replace them with `memcpy` calls.
    /// Off where a libc memcpy cannot be assumed to exist
    /// (freestanding/kernel targets, shader backends): introducing
    /// the call is a link-time dependency the source did not have.
    pub memcpy_idiom: bool,
    /// `-finstrument-functions`: insert `__cyg_profile_func_enter`
    /// / `..._exit` calls at function entries/exits.
    pub instrument_functions: bool,
}

impl Default for OptConfig {
    fn default() -> OptConfig {
        OptConfig {
            vectorize: true,
            max_scalar_int_bits: crate::ty::MAX_SCALAR_INT_BITS,
            fp_reassociate: false,
            memcpy_idiom: true,
            instrument_functions: false,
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
            fp_reassociate: false,
            memcpy_idiom: true,
            instrument_functions: false,
        }
    }

    /// Native x86-64: instruction selection lowers the 128-bit shapes
    /// both vectorizers produce, so they stay enabled. `i128` still
    /// legalizes to limbs.
    pub fn native_with_vectors() -> OptConfig {
        OptConfig {
            vectorize: true,
            ..OptConfig::native()
        }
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
        .add_module_pass(passes::InstrumentFunctions { enabled: cfg.instrument_functions })
        .run(module);
    if !level.optimize() {
        // `-O0` still folds, but only what codegen correctness
        // forces: `always_inline` helpers (their asm operands are
        // constants only once inlined), plain constant arithmetic
        // and branches (`ConstFold`), lattice-provable constants
        // (`Sccp`), and asm operands / branches that read back
        // through a slot (`O0Fold`, path-sensitively). Only then do
        // slots with no debug home promote (`Mem2RegDebugSafe`, for
        // a second `Sccp` round): declared variables keep their
        // frame slots, so `-g` variable homes keep pointing at
        // slots a debugger can read.
        let mut pm = PassManager::new()
            .add_module_pass(level.inline())
            .add_func_pass(passes::ConstFold)
            .add_func_pass(passes::Sccp)
            .add_func_pass(passes::O0Fold)
            .add_func_pass(passes::Mem2RegDebugSafe)
            .add_func_pass(passes::Sccp)
            .add_func_pass(passes::DeadCodeElim)
            .add_module_pass(passes::DeadModuleItems);
        report.extend(pm.run(module));
        return report;
    }
    let mut module_passes = PassManager::new()
        .add_module_pass(level.inline())
        // Before LoopVec (in the function pipeline) claims copy
        // loops for vectorization, and before LowerLibcMemory so
        // constant-length results can still become `Memcpy` insts.
        .add_module_pass(passes::LoopIdiom { enabled: cfg.memcpy_idiom })
        .add_module_pass(passes::LowerLibcMemory)
        .add_module_pass(passes::GlobalConstProp)
        .add_module_pass(passes::MergeReadOnlyGlobals)
        .add_module_pass(passes::DeadModuleItems);
    report.extend(module_passes.run(module));
    report.extend(function_pipeline(cfg, level).run(module));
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
        report.extend(function_pipeline(cfg, level).run(module));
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
    // Pure-call CSE runs here (module passes precede the function
    // passes of this manager): LoopUnroll inside `function_pipeline`
    // may have duplicated an identical call to a pure callee, and
    // merging it now beats letting rotation clone it further.
    let mut late = PassManager::new().add_module_pass(passes::PureCallCse);
    if level.rotates() {
        late = late.add_func_pass(passes::RotateLoops);
    }
    late = late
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

fn function_pipeline(cfg: OptConfig, level: OptLevel) -> PassManager {
    // Every optimized level runs the shrinking passes. The passes
    // that trade code size for speed -- LoopVec/Slp (a vector loop
    // plus a scalar epilogue) and LoopUnroll (one body copy per
    // trip) -- run only where the level asks for speed.
    let vectorize = cfg.vectorize && level.vectorizes();
    // FP reassociation is not transparent: only `-O3`/`-Ofast`
    // (Aggressive) or an explicit `-ffast-math` permit it.
    let fp_reassociate = cfg.fp_reassociate || level == OptLevel::Aggressive;
    let mut pm = PassManager::new().add_func_pass(passes::InsertPreheaders);
    if vectorize {
        // Mem2Reg first: LoopVec recognizes header-param induction
        // variables and reductions, which only exist once the slot
        // loads/stores are gone. LICM next: hoisting invariant
        // address roots (global addresses defined in the body) into
        // the preheader is what lets LoopVec's affine analysis
        // recognize the accesses.
        pm = pm
            .add_func_pass(passes::Sroa)
            .add_func_pass(passes::Mem2Reg)
            .add_func_pass(passes::ConstFold)
            .add_func_pass(passes::Sccp)
            .add_func_pass(passes::Licm)
            // Interchange perfect nests first so the new inner loop
            // is contiguous and LoopVec can take it.
            .add_func_pass(passes::LoopInterchange)
            .add_func_pass(passes::LoopVec::new(fp_reassociate));
    }
    pm = pm
        .add_func_pass(passes::Sroa)
        .add_func_pass(passes::Mem2Reg)
        .add_func_pass(passes::ConstFold)
        .add_func_pass(passes::Sccp);
    if vectorize {
        // SimplifyCfg merges latch blocks into bodies, leaving
        // more loops in LoopVec's canonical two-block shape; run
        // the vectorizer again here, before InstCombine rewrites
        // div/rem-by-constant into magic sequences and LoopUnroll
        // claims the loop for partial unrolling (divmod.c).
        pm = pm
            .add_func_pass(passes::SimplifyCfg)
            .add_func_pass(passes::LoopVec::new(fp_reassociate));
    }
    if let Some((max_trip_count, max_loop_insts)) = level.unroll_limits() {
        pm = pm.add_func_pass(passes::LoopUnroll::with_limits(max_trip_count, max_loop_insts));
    }
    pm = pm
        .add_func_pass(passes::ForwardAggregateCopy)
        .add_func_pass(passes::DeadStoreElim)
        .add_func_pass(passes::LoadStoreForward)
        .add_func_pass(passes::InstCombine)
        .add_func_pass(passes::ScalarizeAggregates)
        .add_func_pass(passes::DeadCodeElim);
    if vectorize {
        pm = pm.add_func_pass(passes::Slp);
    }
    pm = pm
        .add_func_pass(passes::ConstMerge)
        .add_func_pass(passes::Cse::default())
        .add_func_pass(passes::Licm)
        .add_func_pass(passes::SimplifyCfg)
        .add_func_pass(passes::DeadCodeElim);
    pm
}

#[cfg(test)]
mod tests;
