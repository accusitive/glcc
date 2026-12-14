//! Dominator tree and reverse postorder over reachable blocks.

use crate::ir::{Block, Function};

/// Immediate dominators, dominator-tree children, dominance
/// frontiers, and predecessors over the blocks reachable from the
/// entry. `preds`/`idom` serve loop analysis (LICM back edges, SCCP
/// is flow-based and needs none); the prism structurizer reuses the
/// same dominance facts for loop detection.
pub struct DomInfo {
    /// Reachable predecessors of each block, one per branch arm.
    pub preds: Vec<Vec<Block>>,
    /// Immediate dominator of every reachable block except the entry.
    pub idom: Vec<Option<Block>>,
    pub children: Vec<Vec<Block>>,
    /// Dominance frontiers, one list per block. Empty unless built
    /// with [`DomInfo::compute_with_frontiers`]: only Mem2Reg's phi
    /// placement reads them, and the idom-climb construction costs
    /// more than every other field combined on join-heavy CFGs.
    pub df: Vec<Vec<Block>>,
}

impl DomInfo {
    pub fn compute(func: &Function, reachable: &[bool]) -> DomInfo {
        Self::compute_inner(func, reachable, false)
    }

    /// [`DomInfo::compute`] plus dominance frontiers in `df`.
    pub fn compute_with_frontiers(func: &Function, reachable: &[bool]) -> DomInfo {
        Self::compute_inner(func, reachable, true)
    }

    fn compute_inner(func: &Function, reachable: &[bool], want_df: bool) -> DomInfo {
        let count = func.blocks.len();
        let rpo = reverse_postorder(func, reachable);
        let mut rpo_index = vec![usize::MAX; count];
        for (i, &block) in rpo.iter().enumerate() {
            rpo_index[block.index()] = i;
        }

        let mut preds: Vec<Vec<Block>> = vec![Vec::new(); count];
        for &block in &rpo {
            if let Some(term) = &func.blocks[block].term {
                for succ in term.successors() {
                    if reachable[succ.index()] && !preds[succ.index()].contains(&block) {
                        preds[succ.index()].push(block);
                    }
                }
            }
        }

        // Cooper/Harvey/Kennedy: intersect processed predecessors in
        // reverse postorder until the immediate dominators settle.
        let mut idom: Vec<Option<Block>> = vec![None; count];
        let mut changed = true;
        while changed {
            changed = false;
            for &block in rpo.iter().skip(1) {
                let mut new: Option<Block> = None;
                for &pred in &preds[block.index()] {
                    if pred != func.entry && idom[pred.index()].is_none() {
                        continue;
                    }
                    new = Some(match new {
                        None => pred,
                        Some(current) => intersect(pred, current, &idom, &rpo_index, func.entry),
                    });
                }
                if let Some(new) = new
                    && idom[block.index()] != Some(new)
                {
                    idom[block.index()] = Some(new);
                    changed = true;
                }
            }
        }

        let mut children = vec![Vec::new(); count];
        for &block in rpo.iter().skip(1) {
            if let Some(parent) = idom[block.index()] {
                children[parent.index()].push(block);
            }
        }

        // DF(x): a join is in DF(x) when x dominates one of the join's
        // predecessors but not the join itself; the dominator walk
        // visits exactly the x's between the two.
        let mut df = vec![Vec::new(); count];
        if want_df {
            for &join in &rpo {
                if preds[join.index()].len() < 2 {
                    continue;
                }
                for &pred in &preds[join.index()] {
                    let mut runner = pred;
                    while Some(runner) != idom[join.index()] {
                        df[runner.index()].push(join);
                        if runner == func.entry {
                            break;
                        }
                        runner = idom[runner.index()].unwrap_or(func.entry);
                    }
                }
            }
        }

        DomInfo { preds, idom, children, df }
    }

    /// Whether `node` lies below `ancestor` in the dominator tree.
    pub fn dominates(&self, ancestor: Block, node: Block, entry: Block) -> bool {
        let mut current = node;
        loop {
            if current == ancestor {
                return true;
            }
            if current == entry {
                return false;
            }
            match self.idom[current.index()] {
                Some(next) => current = next,
                None => return false,
            }
        }
    }
}

/// Climb two dominators until they meet (RPO indices shrink upward).
fn intersect(mut a: Block, mut b: Block, idom: &[Option<Block>], rpo_index: &[usize], entry: Block) -> Block {
    while a != b {
        while rpo_index[a.index()] > rpo_index[b.index()] {
            a = idom[a.index()].unwrap_or(entry);
        }
        while rpo_index[b.index()] > rpo_index[a.index()] {
            b = idom[b.index()].unwrap_or(entry);
        }
    }
    a
}

/// Reverse postorder over the blocks reachable from the entry;
/// unreachable blocks stay out.
pub fn reverse_postorder(func: &Function, reachable: &[bool]) -> Vec<Block> {
    enum Step {
        Enter(Block),
        Leave(Block),
    }
    let mut post = Vec::new();
    let mut seen = vec![false; func.blocks.len()];
    let mut work = vec![Step::Enter(func.entry)];
    seen[func.entry.index()] = true;
    while let Some(step) = work.pop() {
        match step {
            Step::Enter(block) => {
                work.push(Step::Leave(block));
                if let Some(term) = &func.blocks[block].term {
                    for succ in term.successors().iter().rev() {
                        if reachable[succ.index()] && !seen[succ.index()] {
                            seen[succ.index()] = true;
                            work.push(Step::Enter(*succ));
                        }
                    }
                }
            }
            Step::Leave(block) => post.push(block),
        }
    }
    post.reverse();
    post
}
