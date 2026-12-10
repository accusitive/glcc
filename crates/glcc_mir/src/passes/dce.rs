//! Dead code elimination.

use crate::ir::Function;
use crate::pass::FunctionPass;

/// Remove pure instructions whose result is never used.
#[derive(Default)]
pub struct DeadCodeElim;

impl FunctionPass for DeadCodeElim {
    fn name(&self) -> &'static str {
        "dce"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        use std::collections::HashSet;
        let resident = func.resident_mask();
        let counts = func.count_resident_uses();
        let mut dead = Vec::new();
        for (id, inst) in func.insts.iter_enumerated() {
            if !resident[id.index()] {
                continue;
            }
            if !inst.kind.is_pure() {
                continue;
            }
            if let Some(result) = inst.result
                && counts.get(result.index()).copied().unwrap_or(0) == 0
            {
                dead.push(id);
            }
        }
        if dead.is_empty() {
            return false;
        }
        let gone: HashSet<_> = dead.iter().copied().collect();
        for block in func.blocks.iter_mut() {
            block.insts.retain(|i| !gone.contains(i));
        }
        true
    }
}
