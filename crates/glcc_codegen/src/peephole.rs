//! Machine-IR peepholes that run after selection and before register
//! allocation.
//!
//! Address folding: selection materializes every GEP and alloca address
//! into a virtual register, which then feeds one or more loads/stores.
//! When such a value is only ever used as a memory base, the address
//! computation can be absorbed into the consumer's addressing mode
//! (`[base + disp]`), removing the instruction and its register
//! pressure. Chains (`gep gep`) fold one level per round.

use std::collections::{HashMap, HashSet};

use crate::isa::{SlotKind, TargetIsa};
use crate::machine::{AddrExpr, MFunction, Operand, Reg, VReg, Width};

/// One place a virtual register is read: `f.blocks[block].insts[inst]`
/// operand `opnd`, a memory operand whose base is the register.
#[derive(Clone, Copy)]
struct MemUse {
    block: usize,
    inst: usize,
    opnd: usize,
}

/// Fold pure address computations into their memory consumers. The
/// producer is deleted only once every remaining use is a memory base,
/// so a value that also escapes (say, passed to a call) keeps its
/// register definition.
pub fn fold_addresses(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    for _ in 0..64 {
        let (uses, candidates) = collect(f, isa);
        if candidates.is_empty() {
            return;
        }

        // Uses that can absorb an address: every use is a plain memory
        // base and the folded displacement still encodes cheaply.
        let mut foldable: HashMap<VReg, (AddrExpr, Vec<MemUse>)> = HashMap::new();
        for (_, expr) in candidates.iter().copied() {
            let Some(Some(sites)) = uses.get(&expr.dst) else { continue };
            if sites.is_empty() {
                continue;
            }
            let ok = sites.iter().all(|site| {
                let inst = &f.blocks[site.block].insts[site.inst];
                let Operand::Mem(m) = &inst.ops[site.opnd] else { return false };
                m.sym.is_none()
                    && m.base == Some(Reg::V(expr.dst))
                    && m.index != Some(Reg::V(expr.dst))
                    && (expr.index.is_none() || m.index.is_none())
                    && disp_encodes(isa.name(), inst.width, m.disp + expr.disp)
            });
            if ok {
                foldable.insert(expr.dst, (expr, sites.clone()));
            }
        }
        if foldable.is_empty() {
            return;
        }

        // A producer whose own use is another foldable address is an
        // inner link of a chain: fold its consumers this round, then
        // delete it next round after those consumers are gone.
        let candidate_locs: HashSet<(usize, usize)> = candidates.iter().map(|(loc, _)| *loc).collect();
        let mut delete: HashSet<(usize, usize)> = HashSet::new();
        for (loc, expr) in candidates.iter() {
            let Some((_, sites)) = foldable.get(&expr.dst) else { continue };
            if sites.iter().all(|site| !candidate_locs.contains(&(site.block, site.inst))) {
                delete.insert(*loc);
            }
        }

        let mut rewrote = false;
        for (bi, block) in f.blocks.iter_mut().enumerate() {
            for inst in block.insts.iter_mut() {
                for op in inst.ops.iter_mut() {
                    let Operand::Mem(m) = op else { continue };
                    let Some(Reg::V(v)) = m.base else { continue };
                    let Some((expr, _)) = foldable.get(&v) else { continue };
                    m.base = Some(expr.base);
                    if let Some(index) = expr.index {
                        m.index = Some(index);
                        m.scale = expr.scale;
                    }
                    m.disp += expr.disp;
                    rewrote = true;
                }
            }
            block.insts = std::mem::take(&mut block.insts)
                .into_iter()
                .enumerate()
                .filter_map(|(ii, inst)| (!delete.contains(&(bi, ii))).then_some(inst))
                .collect();
        }

        if delete.is_empty() && !rewrote {
            return;
        }
    }
}

/// Every use of every virtual register, plus the instructions that are
/// pure address computations. A `None` entry records a use that cannot
/// become part of a memory operand (a branch argument, a call argument,
/// a symbol-based memory reference, ...).
fn collect(f: &MFunction, isa: &'static dyn TargetIsa) -> (HashMap<VReg, Option<Vec<MemUse>>>, Vec<((usize, usize), AddrExpr)>) {
    let mut uses: HashMap<VReg, Option<Vec<MemUse>>> = HashMap::new();
    let mut candidates = Vec::new();

    for (bi, block) in f.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if let Some(expr) = isa.addr_expr(inst) {
                candidates.push(((bi, ii), expr));
            }
            for (oi, op) in inst.ops.iter().enumerate() {
                match op {
                    Operand::Reg(Reg::V(v)) | Operand::FixedReg(Reg::V(v), _) => {
                        if !operand_is_def(isa, inst, oi) {
                            note_use(&mut uses, *v, None);
                        }
                    }
                    Operand::Mem(m) => {
                        if let Some(Reg::V(v)) = m.base {
                            let site = (m.sym.is_none() && m.index != Some(Reg::V(v)))
                                .then_some(MemUse { block: bi, inst: ii, opnd: oi });
                            note_use(&mut uses, v, site);
                        }
                        if let Some(Reg::V(v)) = m.index {
                            note_use(&mut uses, v, None);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(branch) = &inst.branch {
                for args in &branch.args {
                    for &v in args {
                        note_use(&mut uses, v, None);
                    }
                }
            }
        }
    }
    (uses, candidates)
}

fn note_use(uses: &mut HashMap<VReg, Option<Vec<MemUse>>>, v: VReg, site: Option<MemUse>) {
    if let Some(slot) = uses.get_mut(&v) {
        match site {
            None => *slot = None,
            Some(site) => {
                if let Some(sites) = slot {
                    sites.push(site);
                }
            }
        }
    } else {
        uses.insert(v, site.map(|site| vec![site]));
    }
}

/// Whether operand `idx` defines a register. Calls carry dynamic
/// argument operands beyond their opcode-table slots; anything without
/// a declared slot is treated as a use, which only makes folding more
/// conservative.
fn operand_is_def(isa: &'static dyn TargetIsa, inst: &crate::machine::MInst, idx: usize) -> bool {
    if inst.op == crate::machine::OpId::MOVE || inst.op == crate::machine::OpId::RELOAD {
        return idx == 0;
    }
    if inst.op.is_pseudo() {
        return false;
    }
    let spec = isa.opcodes().spec(inst.op);
    spec.slots.get(idx).is_some_and(|slot| slot.def && matches!(slot.kind, SlotKind::Reg(_)))
}

/// The final displacement must fit the target's addressing modes (or,
/// on x86-64, a disp32 field).
fn disp_encodes(isa: &str, width: Width, disp: i64) -> bool {
    if isa == "x86_64" {
        return i32::try_from(disp).is_ok();
    }
    let size = width.bytes() as i64;
    (disp >= 0 && disp % size == 0 && disp / size < 4096) || (-256..=255).contains(&disp)
}
