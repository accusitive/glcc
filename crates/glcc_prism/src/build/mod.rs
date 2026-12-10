//! MIR + interface → PrismIR: the structurizer and op lowering.
//!
//! The prism profile guarantees a reducible, goto-free CFG, so the
//! MIR control flow graph reconstructs into a region tree directly:
//! dominator back edges identify the loops, branches find their join
//! by stop-restricted forward reachability, and every remaining edge
//! is a break, continue, or return. SSA joins live in the region
//! statements (see [`crate::ir::Stmt`]): an `if` carries one value per
//! arm into its join registers, a loop carries its per-iteration
//! registers and gathers one value per `break` into its exit
//! registers.
//!
//! Ops lower width-typed: MIR's float and integer forms collapse into
//! one lane-wise [`crate::ir::Alu`] per operation (the operand register
//! types decide float vs integer), source swizzles absorb `ExtractLane`,
//! `FDiv` becomes `rcp` + `mul` (era ISAs have no divide), and the
//! fusion pass at the end sinks single-use copies and recovers `mad`
//! and the `dp3`/`dp4` dot products the frontend's `mul4x4` lowering
//! spread into extract/mul/add trees.
//!
//! The phases live one per module: `cfg` rebuilds the region tree,
//! `lower` maps MIR values and operations, `fuse` runs the peepholes,
//! and `helpers` holds the type/comparison mappings shared by both
//! halves.

mod cfg;
mod fuse;
mod helpers;
mod lower;

use std::collections::{HashMap, HashSet};
use std::vec::Vec;

use glcc_mir::ir::{Block, Function, Module, Value};
use glcc_mir::passes::DomInfo;

use crate::interface::Interface;
use crate::ir::{Body, Program, RegTy, Src, VReg};

use cfg::StopKind;
use helpers::{agg_leaf_count, mir_reg_ty, real_entry};
use lower::PVal;

pub fn build(interface: &Interface, module: &Module, func: &Function) -> Result<Program, String> {
    let mut program = Program {
        name: interface.entry.clone(),
        stage: interface.stage,
        interface: interface.clone(),
        regs: Vec::new(),
        body: Body::new(),
    };
    let mut b = FnBuilder {
        interface,
        module,
        program: &mut program,
        func,
        dom: DomInfo::compute(func, &func.reachable_blocks()),
        visited: HashSet::new(),
        orig_entry: Block::from_usize(0),
    };
    b.orig_entry = real_entry(func);

    // The entry parameters are the interface inputs: one aggregate of
    // input-register sources per parameter, flattened in leaf order
    // across all of them.
    let mut env: HashMap<Value, PVal> = HashMap::new();
    let mut input_index = 0u32;
    for param in func.blocks[b.orig_entry].params.clone() {
        let count = agg_leaf_count(&func.values[param].ty) as u32;
        if input_index + count > interface.inputs.len() as u32 {
            return Err("prism: entry parameters do not match the interface".to_string());
        }
        let sources: Vec<PVal> = (input_index..input_index + count)
            .map(|i| {
                PVal::Src(Src::Input {
                    input: i,
                    swizzle: None,
                    negate: false,
                })
            })
            .collect();
        env.insert(param, PVal::Agg(sources));
        input_index += count;
    }
    if input_index != interface.inputs.len() as u32 {
        return Err("prism: entry parameters do not match the interface".to_string());
    }

    let stops: HashMap<Block, StopKind> = HashMap::new();
    let walk = b.walk(func.entry, &[], &mut env, &stops)?;
    if !walk.exits.is_empty() {
        return Err("prism: control flow leaves the entry point without a return".to_string());
    }
    program.body = walk.body;
    fuse::fuse(&mut program);
    Ok(program)
}

/// The lowering state shared by the structurizer (`cfg`) and the
/// instruction lowering (`lower`).
struct FnBuilder<'a> {
    interface: &'a Interface,
    module: &'a Module,
    program: &'a mut Program,
    func: &'a Function,
    dom: DomInfo,
    visited: HashSet<Block>,
    /// The real entry block: `func.entry` may be a prep-inserted shim
    /// (`br` into this block) so the real entry can host loop phis.
    orig_entry: Block,
}

impl FnBuilder<'_> {
    fn push_reg(&mut self, ty: RegTy) -> VReg {
        self.program.push_reg(ty)
    }

    fn reg_ty(&self, v: Value) -> RegTy {
        mir_reg_ty(&self.func.values[v].ty)
    }
}

/// (breaks, continues) in a loop body, pre-order — a test helper for
/// structurizer shapes.
#[cfg(test)]
pub fn test_controls(body: &Body) -> (usize, usize) {
    super::isa::test_controls_of(body)
}
