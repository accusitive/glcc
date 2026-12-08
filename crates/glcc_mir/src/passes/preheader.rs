//! Dedicated-preheader insertion for natural loops.
//!
//! Loop passes key on a single-entry shape: one outside predecessor
//! whose terminator is an unconditional branch into the header
//! ([`Super::LoopVec`](super::LoopVec) emits its preheader math there,
//! LICM hoists there). Frontend lowering's nested loops violate it —
//! the inner header's only entry edge is one arm of the outer header's
//! conditional branch — so this pass gives every loop header that
//! lacks one a fresh block on its entry edges. The new block carries
//! the header's parameters and forwards them unchanged, which keeps
//! each entry edge's arguments intact.
//!
//! Headers that already have a dedicated preheader, the entry block,
//! and landing pads (whose parameters the unwinder supplies, so no
//! ordinary edge may be routed through them) are left alone.

use std::collections::HashSet;

use crate::ir::{Block, Function, Terminator};
use crate::pass::FunctionPass;

use super::{DomInfo, licm};

/// Insert a dedicated preheader on the entry edges of every loop
/// header.
#[derive(Default)]
pub struct InsertPreheaders;

impl FunctionPass for InsertPreheaders {
    fn name(&self) -> &'static str {
        "insert-preheaders"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        if func.blocks.is_empty() || func.blocks.len() < 3 {
            return false;
        }
        let reachable = func.reachable_blocks();
        let dom = DomInfo::compute(func, &reachable);
        let loops = licm::natural_loops(func, &dom);
        // One header per back edge; deduplicate (the entry test needs
        // the union of the sets rooted at a header).
        let mut headers: Vec<Block> = Vec::new();
        for (header, _) in &loops {
            if reachable[header.index()] && !headers.contains(header) {
                headers.push(*header);
            }
        }
        let mut changed = false;
        for header in headers {
            changed |= insert_preheader(func, &dom, header, &loops);
        }
        changed
    }
}

fn insert_preheader(func: &mut Function, dom: &DomInfo, header: Block, loops: &[(Block, HashSet<Block>)]) -> bool {
    if header == func.entry || func.blocks[header].lpad.is_some() {
        return false;
    }
    // The loop set for this header: every block of every natural loop
    // rooted here.
    let mut set: HashSet<Block> = HashSet::new();
    for (h, blocks) in loops {
        if *h == header {
            set.extend(blocks.iter().copied());
        }
    }
    if set.is_empty() {
        return false;
    }
    let mut outside: Vec<Block> = Vec::new();
    for &block in &set {
        for &pred in &dom.preds[block.index()] {
            if !set.contains(&pred) && !outside.contains(&pred) {
                outside.push(pred);
            }
        }
    }
    if outside.is_empty() {
        return false;
    }
    // Already dedicated: a sole outside predecessor branching straight
    // in. (It dominates the header: it is the only way in.)
    if outside.len() == 1 {
        if let Some(Terminator::Br { dest, .. }) = &func.blocks[outside[0]].term {
            if *dest == header {
                return false;
            }
        }
    }
    // An unwind edge into the header carries unwinder values, not
    // ordinary arguments: routing it through a forwarding block would
    // corrupt the pad's parameters.
    for &pred in &outside {
        if let Some(Terminator::Invoke { unwind, .. }) = &func.blocks[pred].term {
            if *unwind == header {
                return false;
            }
        }
        // Switch edges carry no arguments, so they can only forward
        // into a parameterless header.
        if !func.blocks[header].params.is_empty()
            && matches!(&func.blocks[pred].term, Some(Terminator::Switch { .. }))
        {
            return false;
        }
    }
    let param_tys: Vec<crate::Ty> = func.blocks[header].params.iter().map(|&p| func.values[p].ty.clone()).collect();
    let preheader = func.push_block(param_tys);
    let forward: Vec<crate::ir::Value> = func.blocks[preheader].params.clone();
    for &pred in &outside {
        redirect_entry(func, pred, header, preheader);
    }
    func.blocks[preheader].term = Some(Terminator::Br {
        dest: header,
        args: forward.into_iter().collect(),
    });
    true
}

/// Point every ordinary edge `pred -> header` at `preheader` instead,
/// keeping that edge's arguments (they now bind the preheader's
/// identically-typed parameters).
pub(super) fn redirect_entry(func: &mut Function, pred: Block, header: Block, preheader: Block) {
    let Some(term) = &mut func.blocks[pred].term else { return };
    match term {
        Terminator::Br { dest, .. } => {
            if *dest == header {
                *dest = preheader;
            }
        }
        Terminator::CondBr { then_block, else_block, .. } => {
            if *then_block == header {
                *then_block = preheader;
            }
            if *else_block == header {
                *else_block = preheader;
            }
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, dest) in cases.iter_mut() {
                if *dest == header {
                    *dest = preheader;
                }
            }
            if *default == header {
                *default = preheader;
            }
        }
        Terminator::Invoke { normal, .. } => {
            if *normal == header {
                *normal = preheader;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests;
