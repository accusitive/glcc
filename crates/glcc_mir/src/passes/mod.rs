//! MIR optimization passes and the analyses they share.
//!
//! Each pass lives in its own module (`constfold`, `mem2reg`, `inline`, ...).
//! `common` holds the bits-level folding and value-construction helpers,
//! `memory` the address/escape analysis, and `dom` the dominator tree.

mod aggscalarize;
mod common;
mod constfold;
mod dce;
mod dom;
mod dse;
mod float16;
mod idiom;
mod inline;
mod instrument;
mod mem2reg;
mod memforward;
mod memory;
mod o0fold;
mod preheader;
mod simplifycfg;
mod strength;

pub mod alias;
pub mod constmerge;
pub mod cse;
pub mod global;
pub mod instcombine;
pub mod licm;
pub mod loadstore;
pub mod loopvec;
pub mod mem;
pub mod sccp;
pub mod slp;
pub mod sroa;
pub mod unroll;
pub mod vector;
pub mod wide_int;

pub use aggscalarize::ScalarizeAggregates;
pub use constfold::ConstFold;
pub use constmerge::ConstMerge;
pub use cse::{Cse, PureCallCse};
pub use dce::DeadCodeElim;
pub use dom::{DomInfo, reverse_postorder};
pub use dse::DeadStoreElim;
pub use float16::LegalizeFloat16;
pub use global::{DeadModuleItems, GlobalConstProp, MergeReadOnlyGlobals};
pub use idiom::LoopIdiom;
pub use inline::Inline;
pub use instrument::InstrumentFunctions;
pub use instcombine::InstCombine;
pub use licm::Licm;
pub use loadstore::LoadStoreForward;
pub use loopvec::LoopVec;
pub use mem::LowerLibcMemory;
pub use mem2reg::{Mem2Reg, Mem2RegDebugSafe};
pub use memforward::ForwardAggregateCopy;
pub use memory::escaping_addresses;
pub use o0fold::O0Fold;
pub use preheader::InsertPreheaders;
pub use sccp::Sccp;
pub use simplifycfg::{RotateLoops, SimplifyCfg, SinkBranchArgs};
pub use slp::Slp;
pub use sroa::Sroa;
pub use strength::StrengthReduce;
pub use unroll::{LoopInterchange, LoopUnroll};
pub use wide_int::LegalizeWideInts;

pub(crate) use common::{
    aggregate_leaves, collapse_chains, eval_icmp, fold_ashr_bits, fold_bswap_bits, fold_clz_bits, fold_ctz_bits, fold_div_bits, fold_fcmp_bits, fold_int2_bits,
    fold_mulh_bits, fold_neg_bits, fold_not_bits, fold_popcnt_bits, fold_shift_bits, int_const, unsigned_magic,
    int_ty_bits, make_unit, make_value, mask, undef_value, wrap, zero_const_for,
};
pub(crate) use memory::{AddressInfo, MemoryObject, address_info, non_escaping_stack_slots, range_contains, ranges_may_overlap};

#[cfg(test)]
mod tests;
