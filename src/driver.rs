//! `glcc` command driver: a GCC-shaped command line over the
//! frontend/backend crates.
//!
//! Parsing is a hand-rolled sequential scan rather than clap: link
//! order is significant (`a.o -lfoo b.o` must forward in argv
//! order), unknown options must warn-and-continue for makefile
//! tolerance, and `-x` is a state machine over positionals. All
//! three fight an option-grouping parser; a classifier loop gets
//! them for free, with no new dependencies.
//!
//! # Module map
//!
//! - `args`: argv classification, `-x` state, response files.
//! - `job`: `Job` and its option enums, plus dialect and link-line
//!   queries over it.
//! - `env`: host toolchain, runtime, header, and MSVC tool discovery.
//! - `preprocess`: native `glcc_pp` / `clang -E` selection, depfiles, `-E`.
//! - `compile`: frontend parse/check, MIR lowering, `--emit-mir`, shaders.
//! - `backend`: object emission for Cranelift and the native backend.
//! - `asm`: integrated-assembler (glasm) plumbing and asm-object merging.
//! - `link`: link-line construction, MSVC translation, `ar`/`lib.exe`.
//! - `edg`: the EDG (C++) front-end hooks and cpfe invocation.
//! - `process`: subprocess/temp-file/output plumbing shared by the above.
//! - `run`: entry point, standalone queries, help/version, action dispatch.
//!
//! The public surface (`run`, `parse_args`, `Flavor`, `Job`, `Backend`,
//! `EdgOps`, ...) is re-exported here, so external callers keep using
//! `glcc::driver::...` unchanged.

mod args;
mod asm;
mod backend;
mod compile;
mod edg;
mod env;
mod job;
mod link;
mod preprocess;
mod process;
mod run;

#[cfg(test)]
mod tests;

/// Optimization selector, re-exported from `glcc_mir` so the driver and
/// every other consumer share one definition.
pub use glcc_mir::OptLevel;

pub use self::args::{expand_response_files, parse_args, parse_args_flavor};
pub use self::backend::Backend;
pub use self::edg::{EdgOps, install_edg_ops};
pub use self::job::{Action, ErrorFormat, Flavor, Input, Job, Lang, OrderItem, SaveTemps, language};
pub use self::process::Fail;
pub use self::run::run;
