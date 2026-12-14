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

use crate::isa::{Constraint, SlotKind, TargetIsa};
use crate::machine::{AddrExpr, BlockId, MFunction, MInst, MemOperand, Operand, Reg, VReg, Width};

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
    // First merge `base + (index << k)` into one scaled-index `lea`, so
    // the fold below can absorb the whole address into a memory operand.
    while fold_scaled_adds(f, isa) {}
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

/// Drop register-to-register moves whose source and destination are the
/// same physical register, which the allocator leaves behind after
/// coalescing and which encode as true no-ops. 32-bit moves are kept:
/// they zero the upper half of the register, so dropping one could
/// change a value that later reads all 64 bits.
pub fn drop_self_moves(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    fn keep(inst: &MInst, isa: &'static dyn TargetIsa) -> bool {
        let is_copy = inst.op == crate::machine::OpId::MOVE || isa.is_reg_copy(inst);
        if !is_copy || inst.width == Width::W32 {
            return true;
        }
        match &inst.ops[..] {
            [Operand::Reg(Reg::P(dst)), Operand::Reg(Reg::P(src))] => dst != src,
            _ => true,
        }
    }
    for block in &mut f.blocks {
        block.insts.retain(|inst| keep(inst, isa));
    }
}

/// Fold a register copy into its uses when nothing else needs the
/// destination.
///
/// The allocator answers every fixed-register boundary (an entry
/// parameter leaving its ABI register, a call result entering rax, an
/// edge move) with a separate `mov dst, src`. When the copied value only
/// feeds ordinary operand slots in the same block, every use can read
/// the source directly and the move disappears. The destination must
/// occur nowhere else: a use in another block, a definition, a fixed
/// operand, or an intervening call (which clobbers the source) all keep
/// the copy.
pub fn forward_copies(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if f.blocks.iter().any(|b| b.insts.iter().any(|i| i.asm.is_some())) {
        return;
    }
    for bi in 0..f.blocks.len() {
        let mut i = 0;
        while i < f.blocks[bi].insts.len() {
            let Some((dst, src)) = copy_of(&f.blocks[bi].insts[i]) else {
                i += 1;
                continue;
            };
            if let Some(end) = foldable_copy(f, isa, bi, i, dst, src) {
                for inst in f.blocks[bi].insts.iter_mut().skip(i + 1).take(end - i - 1) {
                    for op in inst.ops.iter_mut() {
                        rename_use(op, dst, src);
                    }
                }
                f.blocks[bi].insts.remove(i);
                continue;
            }
            i += 1;
        }
    }
}

/// Drop a copy whose destination already holds the source's value.
///
/// The allocator introduces copies around fixed-register boundaries and
/// `Reuse` operands. When both the source and destination registers are
/// known to hold one value (the destination was never overwritten since
/// it received the same value), the copy is redundant. Only vector
/// registers are tracked: their copies all model an explicit def slot,
/// so the invalidation below is exhaustive.
pub fn drop_redundant_vec_copies(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if f.blocks.iter().any(|b| b.insts.iter().any(|i| i.asm.is_some())) {
        return;
    }
    let mut next_id = 0u32;
    for block in &mut f.blocks {
        // Equality is only trusted inside one block: a successor can be
        // reached with different register contents.
        let mut vals: std::collections::HashMap<u8, u32> = std::collections::HashMap::new();
        for hw in 0..16u8 {
            next_id += 1;
            vals.insert(hw, next_id);
        }
        let mut fresh = || {
            next_id += 1;
            next_id
        };
        block.insts.retain(|inst| {
            if (inst.op == crate::machine::OpId::MOVE || inst.op == crate::machine::OpId::RELOAD)
                && let [Operand::Reg(Reg::P(dst)), Operand::Reg(Reg::P(src))] = &inst.ops[..]
                && dst.class == crate::machine::RegClass::Vec
                && src.class == crate::machine::RegClass::Vec
            {
                let (d, s) = (dst.hw, src.hw);
                let equal = matches!((vals.get(&d), vals.get(&s)), (Some(a), Some(b)) if a == b);
                // Registers past the seeded range (aarch64
                // v16..v31) start unknown, like at block entry.
                let from = match vals.get(&s) {
                    Some(&from) => from,
                    None => {
                        let f = fresh();
                        vals.insert(s, f);
                        f
                    }
                };
                vals.insert(d, from);
                return !equal;
            }
            // Any other instruction writes its def slots (and, for a
            // call, every volatile register it lists).
            if !inst.op.is_pseudo() && isa.opcodes().spec(inst.op).flags.call {
                for op in isa.opcodes().spec(inst.op).flags.clobbers {
                    if op.class == crate::machine::RegClass::Vec {
                        vals.insert(op.hw, fresh());
                    }
                }
            }
            for (k, op) in inst.ops.iter().enumerate() {
                let dst = match op {
                    Operand::Reg(Reg::P(p)) if p.class == crate::machine::RegClass::Vec => Some(p.hw),
                    Operand::FixedReg(Reg::P(p), _) if p.class == crate::machine::RegClass::Vec => Some(p.hw),
                    _ => None,
                };
                if let Some(hw) = dst.filter(|_| operand_is_def(isa, inst, k)) {
                    vals.insert(hw, fresh());
                }
            }
            true
        });
    }
}

/// Drop spill stores whose slot is dead at that point.
///
/// When every reload of a rematerializable value became a fresh
/// `mov $imm` (or constant-pool load), the allocator's spill store
/// feeding that slot is dead -- but it still costs a store (and a
/// store-to-load-forwarding stall) on every execution of the block
/// holding it, typically the hottest loop latch. Per-slot backward
/// liveness over the block graph finds the dead stores even when the
/// same slot is read on other paths.
pub fn drop_dead_spill_stores(f: &mut MFunction) {
    use crate::machine::OpId;
    if std::env::var("GLCC_NO_SPILLDROP").is_ok_and(|n| f.name.contains(&n)) {
        return;
    }
    if f.blocks.iter().any(|b| b.insts.iter().any(|i| i.asm.is_some())) {
        return;
    }
    // Slot index space: dense positions of the slot ids present.
    let mut ids: Vec<u32> = Vec::new();
    let mut index_of = |s: u32, ids: &mut Vec<u32>| -> usize {
        match ids.iter().position(|&x| x == s) {
            Some(i) => i,
            None => {
                ids.push(s);
                ids.len() - 1
            }
        }
    };
    let slot_of = |op: &Operand| match op {
        Operand::Reg(Reg::Spill(s)) | Operand::FixedReg(Reg::Spill(s), _) => Some(*s),
        _ => None,
    };
    for block in &f.blocks {
        for inst in &block.insts {
            for op in &inst.ops {
                if let Some(s) = slot_of(op) {
                    index_of(s, &mut ids);
                }
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    let nslot = ids.len();
    let at = |s: u32| ids.iter().position(|&x| x == s).expect("collected");
    let nb = f.blocks.len();
    let mut up_use = vec![vec![false; nslot]; nb];
    let mut all_def = vec![vec![false; nslot]; nb];
    for (bi, block) in f.blocks.iter().enumerate() {
        let mut defined = vec![false; nslot];
        for inst in &block.insts {
            let start = usize::from(inst.op == OpId::MOVE);
            for op in inst.ops.iter().skip(start) {
                if let Some(s) = slot_of(op) {
                    let i = at(s);
                    if !defined[i] {
                        up_use[bi][i] = true;
                    }
                }
            }
            if inst.op == OpId::MOVE {
                if let Some(s) = inst.ops.first().and_then(slot_of) {
                    let i = at(s);
                    defined[i] = true;
                    all_def[bi][i] = true;
                }
            }
        }
    }
    let mut live_in = vec![vec![false; nslot]; nb];
    let mut live_out = vec![vec![false; nslot]; nb];
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut new_out = vec![false; nslot];
            for &succ in f.blocks[bi].succs.iter().chain(&f.blocks[bi].unwind_succs) {
                let s = succ as usize;
                if s < nb {
                    for i in 0..nslot {
                        new_out[i] |= live_in[s][i];
                    }
                }
            }
            let mut new_in = up_use[bi].clone();
            for i in 0..nslot {
                if new_out[i] && !all_def[bi][i] {
                    new_in[i] = true;
                }
            }
            if new_in != live_in[bi] || new_out != live_out[bi] {
                live_in[bi] = new_in;
                live_out[bi] = new_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (bi, block) in f.blocks.iter_mut().enumerate() {
        let mut live = live_out[bi].clone();
        let mut keep = vec![true; block.insts.len()];
        for (ii, inst) in block.insts.iter().enumerate().rev() {
            let def_slot = if inst.op == OpId::MOVE { inst.ops.first().and_then(slot_of) } else { None };
            if let Some(s) = def_slot {
                if !live[at(s)] {
                    keep[ii] = false;
                    continue;
                }
                live[at(s)] = false;
            }
            let start = usize::from(inst.op == OpId::MOVE);
            for op in inst.ops.iter().skip(start) {
                if let Some(s) = slot_of(op) {
                    live[at(s)] = true;
                }
            }
        }
        if keep.iter().any(|k| !k) {
            block.insts = std::mem::take(&mut block.insts).into_iter().zip(keep).filter_map(|inst| inst.1.then_some(inst.0)).collect();
        }
    }
}

/// Drop post-RA instructions whose result is never read.
///
/// Selection materializes every constant into a register even when
/// the consumer's encoding takes the immediate directly, leaving
/// `mov $5, %eax` definitions whose value dies unused (entry blocks
/// are full of them, and a recursive leaf pays for several per
/// call). A liveness pass over physical registers finds them: an
/// instruction is dropped when it is a plain copy, a spill reload,
/// or a pure materialization (`is_pure_materialize_op` — mov-imm and
/// lea on x86-64), its destination is dead at that point, and it
/// carries no other role (branch, call, asm). Dropping a copy also
/// drops its source from the live set, so chains of dead copies
/// collapse in the same backward scan.
///
/// The frame and stack pointers are seeded live-out of every block:
/// frame-index memory operands name the frame pointer implicitly
/// (resolved only at frame expansion), so neither register's setup
/// may be collected.
pub fn drop_dead_moves(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    use crate::machine::OpId;
    // Inline asm and any leftover virtual register make the physical
    // liveness below unsound; both are absent in the normal pipeline
    // at this point, but bail rather than guess. (Branch arguments
    // stay as vregs after RA, but they are inert there: the edge
    // moves the allocator inserted carry the values, and successor
    // blocks read physical registers directly.)
    let bail = f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            i.asm.is_some()
                || i.ops.iter().any(|op| matches!(op, Operand::Reg(Reg::V(_)) | Operand::FixedReg(Reg::V(_), _)))
                || (i.op.is_pseudo() && !matches!(i.op, OpId::MOVE | OpId::SPILL | OpId::RELOAD | OpId::RET | OpId::JMP | OpId::NOP | OpId::UNREACHABLE))
        })
    });
    if bail {
        return;
    }

    let reginfo = isa.reginfo();
    let nreg = reginfo.pregs.len();
    let frame_ptr = reginfo.frame_ptr;
    let stack_ptr = reginfo.stack_ptr;
    let idx = |p: crate::machine::PReg| reginfo.preg_index(p);

    // Per-block upward-exposed uses and all defs, for the liveness
    // fixpoint. Register indices are dense positions in `pregs`.
    let nb = f.blocks.len();
    let mut up_use = vec![vec![false; nreg]; nb];
    let mut all_def = vec![vec![false; nreg]; nb];
    for (bi, block) in f.blocks.iter().enumerate() {
        let mut defined = vec![false; nreg];
        for inst in &block.insts {
            let (defs, uses) = inst_regs(isa, inst, frame_ptr);
            for u in uses {
                let i = idx(u);
                if !defined[i] {
                    up_use[bi][i] = true;
                }
            }
            for d in defs {
                let i = idx(d);
                defined[i] = true;
                all_def[bi][i] = true;
            }
        }
    }

    let seed = |set: &mut [bool]| {
        set[idx(frame_ptr)] = true;
        set[idx(stack_ptr)] = true;
    };
    let mut live_in = vec![vec![false; nreg]; nb];
    let mut live_out = vec![vec![false; nreg]; nb];
    for set in &mut live_out {
        seed(set);
    }
    loop {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let mut new_out = vec![false; nreg];
            seed(&mut new_out);
            for &succ in f.blocks[bi].succs.iter().chain(&f.blocks[bi].unwind_succs) {
                let s = succ as usize;
                if s < nb {
                    for i in 0..nreg {
                        new_out[i] |= live_in[s][i];
                    }
                }
            }
            let mut new_in = up_use[bi].clone();
            for i in 0..nreg {
                if new_out[i] && !all_def[bi][i] {
                    new_in[i] = true;
                }
            }
            if new_in != live_in[bi] || new_out != live_out[bi] {
                live_in[bi] = new_in;
                live_out[bi] = new_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (bi, block) in f.blocks.iter_mut().enumerate() {
        let mut live = live_out[bi].clone();
        let mut keep = vec![true; block.insts.len()];
        for (ii, inst) in block.insts.iter().enumerate().rev() {
            let candidate = (inst.op == OpId::MOVE || inst.op == OpId::RELOAD || isa.is_pure_materialize_op(inst.op) || isa.is_dead_load_op(inst.op))
                && inst.branch.is_none()
                && inst.call_args.is_none()
                && inst.eh_unwind.is_none()
                && inst.jump_table.is_none();
            let dead = candidate && matches!(&inst.ops[..], [Operand::Reg(Reg::P(p)), ..] if *p != frame_ptr && *p != stack_ptr && !live[idx(*p)]);
            if dead {
                keep[ii] = false;
                continue;
            }
            let (defs, uses) = inst_regs(isa, inst, frame_ptr);
            for d in defs {
                live[idx(d)] = false;
            }
            for u in uses {
                live[idx(u)] = true;
            }
        }
        if keep.iter().any(|k| !k) {
            block.insts = std::mem::take(&mut block.insts).into_iter().zip(keep).filter_map(|(inst, k)| k.then_some(inst)).collect();
        }
    }
}

/// Physical registers one instruction defines and reads. Definitions
/// come from the opcode table's def slots (plus a call's clobber
/// list); tied two-address slots appear as both (their use sits in
/// its own operand slot). A frame-index memory base reads the frame
/// pointer.
pub(crate) fn inst_regs(isa: &'static dyn TargetIsa, inst: &MInst, frame_ptr: crate::machine::PReg) -> (Vec<crate::machine::PReg>, Vec<crate::machine::PReg>) {
    let mut defs = Vec::new();
    let mut uses = Vec::new();
    for (k, op) in inst.ops.iter().enumerate() {
        let is_def = operand_is_def(isa, inst, k);
        match op {
            Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => {
                if is_def {
                    defs.push(*p);
                } else {
                    uses.push(*p);
                }
            }
            Operand::Mem(m) => {
                for r in [m.base, m.index] {
                    if let Some(Reg::P(p)) = r {
                        uses.push(p);
                    }
                }
                if matches!(m.base, Some(Reg::FI(_))) {
                    uses.push(frame_ptr);
                }
            }
            _ => {}
        }
    }
    let spec = isa.opcodes().spec(inst.op);
    if spec.flags.call {
        defs.extend(spec.flags.clobbers.iter().copied());
    }
    (defs, uses)
}

/// `(dst, src)` when `inst` is a whole-register copy between two
/// physical registers of the same class.
fn copy_of(inst: &MInst) -> Option<(crate::machine::PReg, crate::machine::PReg)> {
    if inst.op != crate::machine::OpId::MOVE || inst.width != Width::W64 {
        return None;
    }
    match &inst.ops[..] {
        [Operand::Reg(Reg::P(dst)), Operand::Reg(Reg::P(src))] if dst != src => Some((*dst, *src)),
        _ => None,
    }
}

fn rename_use(op: &mut Operand, dst: crate::machine::PReg, src: crate::machine::PReg) {
    match op {
        Operand::Reg(Reg::P(p)) if *p == dst => *op = Operand::Reg(Reg::P(src)),
        Operand::Mem(m) => {
            if m.base == Some(Reg::P(dst)) {
                m.base = Some(Reg::P(src));
            }
            if m.index == Some(Reg::P(dst)) {
                m.index = Some(Reg::P(src));
            }
        }
        _ => {}
    }
}

/// Whether the copy at `(bi, i)` can be folded away, and the exclusive
/// end of the range of instructions whose uses may be renamed.
///
/// The copied value is only live until the block redefines the
/// destination: uses before that redefinition read the copy, later ones
/// read the new value. The source must not be written (or destroyed by
/// a call) before the last renamed use.
fn foldable_copy(f: &MFunction, isa: &'static dyn TargetIsa, bi: usize, i: usize, dst: crate::machine::PReg, src: crate::machine::PReg) -> Option<usize> {
    let mut end = f.blocks[bi].insts.len();
    let mut last_use = i;
    for (b, block) in f.blocks.iter().enumerate() {
        for (j, inst) in block.insts.iter().enumerate() {
            // A RET operand must hold its value in the ABI return
            // register at the ret: after RA it reads as an ordinary
            // physical use, but renaming it to the copy's source
            // would leave the return value in the wrong register.
            if inst.op == crate::machine::OpId::RET
                && inst
                    .ops
                    .iter()
                    .any(|op| matches!(op, Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) if *p == dst))
            {
                return None;
            }
            for (k, op) in inst.ops.iter().enumerate() {
                match op {
                    Operand::Reg(Reg::P(p)) if *p == dst => {
                        if b == bi && j == i && k == 0 {
                            continue;
                        }
                        if b != bi || j <= i {
                            return None;
                        }
                        // A use pinned to a physical register by the
                        // opcode table (the x86 %cl shift count, div's
                        // %rax/%rdx) must stay in that register: renaming
                        // it to the copy's source would leave the encoder
                        // reading the pinned register, now holding garbage.
                        if !inst.op.is_pseudo()
                            && !isa.opcodes().spec(inst.op).flags.call
                            && let Some(Constraint::Fixed(pinned)) = isa.opcodes().spec(inst.op).slots.get(k).map(|s| s.constraint)
                            && pinned != src
                        {
                            return None;
                        }
                        if operand_is_def(isa, inst, k) {
                            // A redefinition ends the copied value's
                            // life. Keep the copy if the same
                            // instruction also reads the old value.
                            if j < end {
                                end = j;
                            }
                            continue;
                        }
                        if j < end {
                            last_use = last_use.max(j);
                        }
                    }
                    Operand::FixedReg(Reg::P(p), _) if *p == dst => return None,
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if r == Some(Reg::P(dst)) {
                                if b != bi || j <= i {
                                    return None;
                                }
                                if j < end {
                                    last_use = last_use.max(j);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    // A definition of the destination at the end of the renamed range
    // that also reads it still reads the old value there: a
    // two-address register operand, or a memory operand naming it as
    // base/index (`load rcx, (%rcx)`). The mem case is easy to miss
    // because the destination slot is scanned first and sets `end`
    // before the mem operand's use is seen.
    if end < f.blocks[bi].insts.len() {
        let inst = &f.blocks[bi].insts[end];
        let reads_dst = inst.ops.iter().enumerate().any(|(k, op)| match op {
            Operand::Reg(Reg::P(p)) => *p == dst && !operand_is_def(isa, inst, k),
            Operand::Mem(m) => m.base == Some(Reg::P(dst)) || m.index == Some(Reg::P(dst)),
            _ => false,
        });
        if reads_dst {
            last_use = last_use.max(end);
        }
    }
    if last_use >= end {
        return None;
    }
    for (j, inst) in f.blocks[bi].insts.iter().enumerate().take(last_use + 1).skip(i + 1) {
        if isa.opcodes().spec(inst.op).flags.call {
            return None;
        }
        let defines_src = inst.ops.iter().enumerate().any(|(k, op)| {
            let is_src = matches!(op, Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) if *p == src);
            is_src && operand_is_def(isa, inst, k)
        });
        // The final use reads before the same instruction writes (uses
        // precede defs), so a definition of the source there is safe;
        // an earlier one would change the value later uses would see.
        if defines_src && j < last_use {
            return None;
        }
    }
    Some(end)
}

/// Remove a `test r, r` whose flags the preceding instruction already
/// computed identically (a bitwise AND/OR/XOR writing `r`). Those
/// instructions set ZF/SF from the result and clear CF/OF, exactly like
/// the self-test, so the test is pure overhead.
pub fn drop_self_tests(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    for block in &mut f.blocks {
        let mut i = 1;
        while i < block.insts.len() {
            let redundant = isa
                .self_test_reg(&block.insts[i])
                .is_some_and(|reg| block.insts[i].width == block.insts[i - 1].width && isa.self_test_flags(&block.insts[i - 1]) == Some(reg));
            if redundant {
                block.insts.remove(i);
            } else {
                i += 1;
            }
        }
    }
}

/// Remove forwarding blocks left over from critical-edge splitting.
///
/// `sel` splits every critical edge because regalloc2 cannot place edge
/// moves on one. The forwarding block it creates holds nothing but a
/// jump, so after allocation it is pure overhead — one taken branch per
/// entry, and a block that defeats fallthrough. A forwarding block has
/// exactly one predecessor, so redirect that predecessor straight to
/// the real target and compact the block away.
///
/// Only blocks reachable through an ordinary edge are candidates: a
/// call's unwind entry is addressed by the call instruction rather than
/// a successor list, so it is left alone.
pub fn bypass_forwarding_blocks(f: &mut MFunction) {
    let n = f.blocks.len();
    let mut preds = vec![0u32; n];
    let mut unwind_entry = vec![false; n];
    for b in &f.blocks {
        for &s in b.succs.iter().chain(&b.unwind_succs) {
            preds[s as usize] += 1;
        }
        for inst in &b.insts {
            if let Some(target) = inst.eh_unwind {
                unwind_entry[target as usize] = true;
            }
        }
    }

    let mut redirect: Vec<Option<BlockId>> = vec![None; n];
    for i in 1..n {
        if unwind_entry[i] || preds[i] != 1 {
            continue;
        }
        let block = &f.blocks[i];
        let [inst] = &block.insts[..] else { continue };
        if inst.op != crate::machine::OpId::JMP {
            continue;
        }
        let Some(branch) = &inst.branch else { continue };
        let [target] = branch.targets[..] else { continue };
        redirect[i] = Some(target);
    }

    // Follow chains of forwarding blocks. A chain that loops back on
    // itself (an empty infinite loop) cannot be bypassed.
    for i in 1..n {
        let Some(mut target) = redirect[i] else { continue };
        let mut seen = vec![false; n];
        seen[i] = true;
        loop {
            match redirect[target as usize] {
                Some(next) if next != target && !seen[next as usize] => {
                    seen[next as usize] = true;
                    target = next;
                }
                _ => break,
            }
        }
        redirect[i] = ((target as usize) != i).then_some(target);
    }
    if redirect.iter().all(Option::is_none) {
        return;
    }

    let mut remap = vec![0u32; n];
    let mut kept = 0u32;
    for (i, slot) in remap.iter_mut().enumerate() {
        if redirect[i].is_none() {
            *slot = kept;
            kept += 1;
        }
    }
    let resolve = |remap: &[u32], redirect: &[Option<BlockId>], b: BlockId| -> BlockId {
        let b = redirect[b as usize].unwrap_or(b);
        remap[b as usize]
    };

    let mut blocks = std::mem::take(&mut f.blocks);
    for (i, block) in blocks.iter_mut().enumerate() {
        if redirect[i].is_some() {
            continue;
        }
        for s in block.succs.iter_mut().chain(block.unwind_succs.iter_mut()) {
            *s = resolve(&remap, &redirect, *s);
        }
        for inst in block.insts.iter_mut() {
            if let Some(branch) = &mut inst.branch {
                for t in branch.targets.iter_mut() {
                    *t = resolve(&remap, &redirect, *t);
                }
            }
            if let Some(target) = &mut inst.eh_unwind {
                *target = resolve(&remap, &redirect, *target);
            }
            if let Some(table) = &mut inst.jump_table {
                for t in table.entries.iter_mut() {
                    *t = resolve(&remap, &redirect, *t);
                }
            }
            inst.fallthrough = None;
        }
    }
    f.blocks = blocks.into_iter().enumerate().filter(|(i, _)| redirect[*i].is_none()).map(|(_, b)| b).collect();
}

/// Whether `inst` may sit between a load and its folded consumer:
/// a pure register write that neither redefines the load's result
/// nor touches memory (or calls, or branches), so moving the access
/// to the consumer point changes nothing observable.
fn fold_window_transparent(inst: &MInst, result: VReg, isa: &'static dyn TargetIsa) -> bool {
    if inst.branch.is_some() || inst.asm.is_some() {
        return false;
    }
    let spec = isa.opcodes().spec(inst.op);
    if spec.flags.call {
        return false;
    }
    for (idx, op) in inst.ops.iter().enumerate() {
        match op {
            Operand::Mem(_) => return false,
            Operand::Reg(Reg::V(v)) | Operand::FixedReg(Reg::V(v), _) if *v == result && spec.slots.get(idx).is_some_and(|s| s.def) => return false,
            _ => {}
        }
    }
    true
}

/// Fold a load into its only consumer's memory operand.
///
/// Lowering and selection keep `%v = load %addr; %r = add %s, %v` as
/// two instructions, but x86 can read the source straight from memory
/// (`add (%addr), dst`). A load folded this way disappears entirely,
/// which is one fewer instruction and one fewer live register. The
/// consumer may sit a few instructions later (const materialization
/// for a fused compare often intervenes) as long as everything in
/// between is transparent to the fold (see
/// `fold_window_transparent`).
pub fn fold_loads(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if isa.load_op().is_none() {
        return;
    }

    let mut uses: HashMap<VReg, u32> = HashMap::new();
    for block in &f.blocks {
        for inst in &block.insts {
            let spec = isa.opcodes().spec(inst.op);
            for (i, op) in inst.ops.iter().enumerate() {
                if spec.slots.get(i).is_some_and(|slot| slot.def) {
                    continue;
                }
                match op {
                    Operand::Reg(Reg::V(v)) | Operand::FixedReg(Reg::V(v), _) => *uses.entry(*v).or_insert(0) += 1,
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::V(v)) = r {
                                *uses.entry(v).or_insert(0) += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(br) = &inst.branch {
                for args in &br.args {
                    for v in args {
                        *uses.entry(*v).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    for block in &mut f.blocks {
        let mut i = 0;
        while i + 1 < block.insts.len() {
            let (result, mem, width) = match (&block.insts[i].op, &block.insts[i].ops[..]) {
                (op, [Operand::Reg(Reg::V(v)), Operand::Mem(m)]) if isa.is_load_op(*op) => (*v, m.clone(), block.insts[i].width),
                _ => {
                    i += 1;
                    continue;
                }
            };
            if uses.get(&result).copied().unwrap_or(0) != 1 {
                i += 1;
                continue;
            }
            // Find the consumer within a small window. A load feeding
            // the tied left operand of a commutative two-address op
            // (`*p + v`) folds after swapping operands: the
            // destination then ties to the right operand and the load
            // becomes the memory source (`add (%rdi), %rsi`).
            let mut found: Option<(usize, usize, bool)> = None;
            for j in i + 1..=(i + 4).min(block.insts.len() - 1) {
                if !(i + 1..j).all(|k| fold_window_transparent(&block.insts[k], result, isa)) {
                    break;
                }
                let cand = &block.insts[j];
                let Some(slot) = isa.memory_source_slot(cand) else { continue };
                if isa.memory_source_width(cand) != width {
                    continue;
                }
                if matches!(cand.ops.get(slot), Some(Operand::Reg(Reg::V(v))) if *v == result) {
                    found = Some((j, slot, false));
                    break;
                }
                if isa.name() == "x86_64" && slot == 2 {
                    use crate::x64::tables::{Op, op_id};
                    let commutative = matches!(
                        cand.op,
                        x if [op_id(Op::AddRR), op_id(Op::AndRR), op_id(Op::OrRR), op_id(Op::XorRR), op_id(Op::ImulRR), op_id(Op::AddSS), op_id(Op::AddSD), op_id(Op::MulSS), op_id(Op::MulSD)].contains(&x)
                    );
                    if commutative && matches!(cand.ops.get(1), Some(Operand::Reg(Reg::V(v))) if *v == result) && matches!(cand.ops.get(2), Some(Operand::Reg(_))) {
                        found = Some((j, slot, true));
                        break;
                    }
                }
            }
            let Some((j, slot, swap)) = found else {
                i += 1;
                continue;
            };
            if swap {
                block.insts[j].ops.swap(1, 2);
            }
            block.insts[j].ops[slot] = Operand::Mem(mem);
            block.insts.remove(i);
            // The consumer shifted to j-1; insts before it were
            // already examined (and hold no loads: they are
            // memory-free by the transparency check).
            i = j;
        }
    }
}

/// Multiply by a small constant as `lea` sequences (`x*3` is
/// `lea (x,x,2)`, `x*10` a `lea` plus an add), which are one-cycle
/// and flag-free where `imul` is three. Only constants a single
/// scaled `lea` (or one such plus an add/sub/neg) can reach are
/// rewritten; `imul`'s flags are never consumed (compares always
/// re-emit their own `cmp`/`test`), so dropping them is safe.
pub fn lea_multiply(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if isa.name() != "x86_64" {
        return;
    }
    use crate::machine::VReg;
    use crate::x64::tables::{Op, op_id};
    fn fresh(f: &mut MFunction) -> VReg {
        let v = VReg(f.num_vregs);
        f.num_vregs += 1;
        f.vreg_class.push(crate::machine::RegClass::Gpr);
        v
    }
    fn lea(dst: VReg, src: VReg, scale: u8, width: Width, loc: Option<glcc_mir::Location>) -> MInst {
        let mut inst = MInst::new(
            op_id(Op::Lea),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(MemOperand { base: Some(Reg::V(src)), index: Some(Reg::V(src)), scale, disp: 0, sym: None }),
            ],
        );
        inst.loc = loc;
        inst
    }
    fn binop(op: Op, dst: VReg, a: VReg, b: VReg, width: Width, loc: Option<glcc_mir::Location>) -> MInst {
        let mut inst = MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]);
        inst.loc = loc;
        inst
    }
    fn neg(dst: VReg, src: VReg, width: Width, loc: Option<glcc_mir::Location>) -> MInst {
        let mut inst = MInst::new(op_id(Op::Neg), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]);
        inst.loc = loc;
        inst
    }
    for bi in 0..f.blocks.len() {
        let insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut out: Vec<MInst> = Vec::with_capacity(insts.len());
        for inst in insts {
            // `x * k` arrives as `imul$ k`; `x << s` (which is what
            // `x * 2^s` and `x + x` become in MIR) arrives as `shl$ s`
            // and folds for s in 1..=3 (mag 2/4/8).
            let shape = match (&inst.ops[..], inst.width) {
                ([Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(k)], Width::W32 | Width::W64) if inst.op == op_id(Op::ImulI) => {
                    Some((*dst, *src, *k, false))
                }
                ([Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(s)], Width::W32 | Width::W64) if inst.op == op_id(Op::ShlI) && (1..=3).contains(s) => {
                    Some((*dst, *src, 1i64 << *s, true))
                }
                _ => None,
            };
            let Some((dst, src, k, from_shift)) = shape else {
                out.push(inst);
                continue;
            };
            let (mag, negated) = if from_shift {
                (k, false)
            } else if k < 0 {
                (-k, true)
            } else {
                (k, false)
            };
            // MemOperand scale is log2 of the index multiplier.
            let scale: u8 = match mag {
                2 => 0,
                3 | 6 => 1,
                4 | 5 | 10 => 2,
                8 | 9 | 7 => 3,
                _ => {
                    out.push(inst);
                    continue;
                }
            };
            let width = inst.width;
            let loc = inst.loc;
            match mag {
                3 | 5 | 9 => {
                    if negated {
                        let t = fresh(f);
                        out.push(lea(t, src, scale, width, loc));
                        out.push(neg(dst, t, width, loc));
                    } else {
                        out.push(lea(dst, src, scale, width, loc));
                    }
                }
                6 | 10 => {
                    let t = fresh(f);
                    out.push(lea(t, src, scale, width, loc));
                    let mid = if negated { fresh(f) } else { dst };
                    out.push(binop(Op::AddRR, mid, t, t, width, loc));
                    if negated {
                        out.push(neg(dst, mid, width, loc));
                    }
                }
                2 => {
                    // `x << 1`: lea (x, x, 1) needs no separate add.
                    out.push(lea(dst, src, 0, width, loc));
                }
                4 | 8 => {
                    // `x << 2` / `x << 3`: index-only lea, scaled.
                    let mut inst = MInst::new(
                        op_id(Op::Lea),
                        width,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(dst)),
                            Operand::Mem(MemOperand { base: None, index: Some(Reg::V(src)), scale, disp: 0, sym: None }),
                        ],
                    );
                    inst.loc = loc;
                    out.push(inst);
                }
                _ => {
                    // 7: 8x - x, the lea carries no base.
                    debug_assert_eq!(mag, 7);
                    let t = fresh(f);
                    let mut inst = MInst::new(
                        op_id(Op::Lea),
                        width,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(t)),
                            Operand::Mem(MemOperand { base: None, index: Some(Reg::V(src)), scale: 3, disp: 0, sym: None }),
                        ],
                    );
                    inst.loc = loc;
                    out.push(inst);
                    let mid = if negated { fresh(f) } else { dst };
                    out.push(binop(Op::SubRR, mid, t, src, width, loc));
                    if negated {
                        out.push(neg(dst, mid, width, loc));
                    }
                }
            }
        }
        f.blocks[bi].insts = out;
    }
}

/// Rotate idioms (`(x << n) | (x >> (w-n))` and its mirror) as one
/// `rol`/`ror`. The shifts must be adjacent in effect: single-use
/// results of one source, combined by one `or`, either with
/// constant counts summing to the width or with the variable count
/// chains the lowering emits (`n & mask`, `(w - (n & mask)) & mask`;
/// the chain's dead instructions are deleted with the shift pair).
pub fn fold_rotates(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if isa.name() != "x86_64" {
        return;
    }
    use crate::x64::tables::{Op, op_id};
    for block in &mut f.blocks {
        loop {
            let mut defs: HashMap<VReg, usize> = HashMap::new();
            let mut uses: HashMap<VReg, u32> = HashMap::new();
            for (i, inst) in block.insts.iter().enumerate() {
                for (oi, op) in inst.ops.iter().enumerate() {
                    match op {
                        Operand::Reg(Reg::V(v)) => {
                            if operand_is_def(isa, inst, oi) {
                                defs.insert(*v, i);
                            } else {
                                *uses.entry(*v).or_insert(0) += 1;
                            }
                        }
                        Operand::Mem(m) => {
                            for r in [m.base, m.index] {
                                if let Some(Reg::V(v)) = r {
                                    *uses.entry(v).or_insert(0) += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let is_and_mask = |idx: usize, bits: i64| -> Option<VReg> {
                let inst = &block.insts[idx];
                match (&inst.ops[..], inst.op) {
                    ([Operand::Reg(Reg::V(_)), Operand::Reg(Reg::V(src)), Operand::Imm(m)], op) if op == op_id(Op::AndI) && *m == bits - 1 => Some(*src),
                    _ => None,
                }
            };
            let mut rewritten: Option<(usize, MInst, Vec<usize>)> = None;
            'scan: for oi in 0..block.insts.len() {
                let inst = &block.insts[oi];
                if inst.op != op_id(Op::OrRR) {
                    continue;
                }
                let bits: i64 = match inst.width {
                    Width::W32 => 32,
                    Width::W64 => 64,
                    _ => continue,
                };
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(l)), Operand::Reg(Reg::V(r))] = &inst.ops[..] else { continue };
                let (dst, l, r) = (*dst, *l, *r);
                let (Some(&ldi), Some(&rdi)) = (defs.get(&l), defs.get(&r)) else { continue };
                if uses.get(&l).copied().unwrap_or(0) != 1 || uses.get(&r).copied().unwrap_or(0) != 1 {
                    continue;
                }
                // (is_left, source, count operand)
                let or_width = inst.width;
                let classify = |idx: usize| -> Option<(bool, VReg, Operand)> {
                    let inst = &block.insts[idx];
                    match (&inst.ops[..], inst.op, inst.width) {
                        ([Operand::Reg(Reg::V(_)), Operand::Reg(Reg::V(x)), c], op, w) if w == or_width => {
                            let left = if op == op_id(Op::ShlI) || op == op_id(Op::ShlCl) {
                                Some(true)
                            } else if op == op_id(Op::ShrI) || op == op_id(Op::ShrCl) {
                                Some(false)
                            } else {
                                None
                            }?;
                            Some((left, *x, c.clone()))
                        }
                        _ => None,
                    }
                };
                let Some((l_left, lx, lcount)) = classify(ldi) else { continue };
                let Some((r_left, rx, rcount)) = classify(rdi) else { continue };
                if lx != rx || l_left == r_left {
                    continue;
                }
                let (shl_idx, shr_idx, shl_count, shr_count) = if l_left { (ldi, rdi, &lcount, &rcount) } else { (rdi, ldi, &rcount, &lcount) };
                let make = |op: Op, count: Operand| {
                    let mut m = MInst::new(op_id(op), inst.width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(lx)), count]);
                    m.loc = inst.loc;
                    m
                };
                // Constant counts summing to the operand width.
                if let (Operand::Imm(ks), Operand::Imm(kr)) = (shl_count, shr_count) {
                    if ks + kr == bits && (1..bits).contains(ks) {
                        // RolI takes the left count, RorI the right
                        // one; passing ks to RorI computes rol(kr).
                        let (op, count) = if l_left { (Op::RolI, *ks) } else { (Op::RorI, *kr) };
                        rewritten = Some((oi, make(op, Operand::Imm(count)), vec![shl_idx, shr_idx]));
                        break 'scan;
                    }
                    continue;
                }
                let (Operand::Reg(Reg::V(cn_shl)), Operand::Reg(Reg::V(cn_shr))) = (shl_count, shr_count) else { continue };
                // Variable counts: one side is `n & mask` directly, the
                // other is `(bits - that) & mask`.
                let chain = |other_count: VReg, base_count: VReg| -> Option<Vec<usize>> {
                    let and_idx = *defs.get(&other_count)?;
                    is_and_mask(and_idx, bits)?;
                    let s = match &block.insts[and_idx].ops[1] {
                        Operand::Reg(Reg::V(s)) => *s,
                        _ => return None,
                    };
                    if uses.get(&s).copied().unwrap_or(0) != 1 {
                        return None;
                    }
                    let sub_idx = *defs.get(&s)?;
                    let sub = &block.insts[sub_idx];
                    let ok = match (&sub.ops[..], sub.op) {
                        ([Operand::Reg(Reg::V(_)), Operand::Imm(k), Operand::Reg(Reg::V(b))], op) if op == op_id(Op::SubI) => *k == bits && *b == base_count,
                        ([Operand::Reg(Reg::V(_)), Operand::Reg(Reg::V(kreg)), Operand::Reg(Reg::V(b))], op) if op == op_id(Op::SubRR) && *b == base_count => {
                            let kidx = *defs.get(kreg)?;
                            matches!(&block.insts[kidx].ops[1], Operand::Imm(k) if *k == bits)
                                && matches!(block.insts[kidx].op, x if x == op_id(Op::MovRI) || x == op_id(Op::MovRI64))
                        }
                        _ => false,
                    };
                    ok.then_some(vec![and_idx, sub_idx])
                };
                // Count operands may pass through copies (`mov c, n&mask`
                // before the shift): chase to the producing insts.
                let chase = |v: VReg| -> (VReg, Vec<usize>) {
                    let mut cur = v;
                    let mut copies = Vec::new();
                    for _ in 0..4 {
                        let Some(&idx) = defs.get(&cur) else { break };
                        let inst = &block.insts[idx];
                        let is_copy = inst.op == crate::machine::OpId::MOVE || inst.op == op_id(Op::MovRR);
                        match (&inst.ops[..], is_copy) {
                            ([Operand::Reg(Reg::V(_)), Operand::Reg(Reg::V(s))], true) => {
                                copies.push(idx);
                                cur = *s;
                            }
                            _ => break,
                        }
                    }
                    (cur, copies)
                };
                let (cn_shl_u, shl_copies) = chase(*cn_shl);
                let (cn_shr_u, shr_copies) = chase(*cn_shr);
                let single_use_copies = |copies: &[usize]| -> Vec<usize> {
                    let mut out = Vec::new();
                    for &i in copies {
                        if let Operand::Reg(Reg::V(v)) = &block.insts[i].ops[0]
                            && uses.get(v).copied().unwrap_or(0) == 1
                        {
                            out.push(i);
                        }
                    }
                    out
                };
                if let Some(mut dead) = chain(cn_shl_u, cn_shr_u)
                    && defs.get(&cn_shr_u).is_some_and(|&i| is_and_mask(i, bits).is_some())
                {
                    // shr count is the direct `n & mask`: rotate right.
                    dead.extend(single_use_copies(&shl_copies));
                    dead.extend(single_use_copies(&shr_copies));
                    dead.extend([shl_idx, shr_idx]);
                    rewritten = Some((oi, make(Op::RorCl, Operand::Reg(Reg::V(cn_shr_u))), dead));
                    break 'scan;
                }
                if let Some(mut dead) = chain(cn_shr_u, cn_shl_u)
                    && defs.get(&cn_shl_u).is_some_and(|&i| is_and_mask(i, bits).is_some())
                {
                    dead.extend(single_use_copies(&shl_copies));
                    dead.extend(single_use_copies(&shr_copies));
                    dead.extend([shl_idx, shr_idx]);
                    rewritten = Some((oi, make(Op::RolCl, Operand::Reg(Reg::V(cn_shl_u))), dead));
                    break 'scan;
                }
            }
            let Some((oi, replacement, dead)) = rewritten else { break };
            let mut out: Vec<MInst> = Vec::with_capacity(block.insts.len());
            for (i, inst) in std::mem::take(&mut block.insts).into_iter().enumerate() {
                if i == oi {
                    out.push(replacement.clone());
                } else if !dead.contains(&i) {
                    out.push(inst);
                }
            }
            block.insts = out;
        }
    }
}

/// `t = x << k; r = a + t` (or `a - t`) as one shifted-register
/// add/sub (`add r, a, x, lsl #k`). Runs after address folding, so
/// remaining pairs are value arithmetic, not addressing. Adjacent
/// single-use pairs only, like `fold_loads`.
pub fn fold_shifted_adds(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if isa.name() != "aarch64" {
        return;
    }
    use crate::aarch64::tables::{Op, op_id};
    let mut uses: HashMap<VReg, u32> = HashMap::new();
    for block in &f.blocks {
        for inst in &block.insts {
            for (i, op) in inst.ops.iter().enumerate() {
                if operand_is_def(isa, inst, i) {
                    continue;
                }
                match op {
                    Operand::Reg(Reg::V(v)) => *uses.entry(*v).or_insert(0) += 1,
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::V(v)) = r {
                                *uses.entry(v).or_insert(0) += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for block in &mut f.blocks {
        let mut i = 0;
        while i + 1 < block.insts.len() {
            let pair = match (&block.insts[i].ops[..], &block.insts[i + 1].ops[..]) {
                (
                    [Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src)), Operand::Imm(k)],
                    [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))],
                ) if block.insts[i].op == op_id(Op::ShlI)
                    && block.insts[i].width == block.insts[i + 1].width
                    && (0..=63).contains(k)
                    && uses.get(t).copied().unwrap_or(0) == 1 =>
                    Some((*t, *src, *k, *dst, *x, *y, block.insts[i + 1].op)),
                _ => None,
            };
            let Some((t, src, k, dst, x, y, add_op)) = pair else {
                i += 1;
                continue;
            };
            let shifted = if add_op == op_id(Op::AddRR) {
                let other = if x == t && y != t {
                    y
                } else if y == t && x != t {
                    x
                } else {
                    i += 1;
                    continue;
                };
                MInst::new(op_id(Op::AddLsl), block.insts[i + 1].width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(other)), Operand::Reg(Reg::V(src)), Operand::Imm(k)])
            } else if add_op == op_id(Op::SubRR) && y == t && x != t {
                MInst::new(op_id(Op::SubLsl), block.insts[i + 1].width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(src)), Operand::Imm(k)])
            } else {
                i += 1;
                continue;
            };
            let loc = block.insts[i + 1].loc;
            let mut shifted = shifted;
            shifted.loc = loc;
            block.insts[i + 1] = shifted;
            block.insts.remove(i);
        }
    }
}

/// Merge `base + (index << k)` into one `lea` with a scaled index.
///
/// Lowering turns `a[i]` into `base + i * elem_size` with a shift or
/// multiply for the element size, so the add and the scaling are two
/// instructions before the address even reaches its load. A scaled
/// index is one `lea`, which the address fold then absorbs into the
/// consumer's memory operand. Every use of the scaled value must be
/// such an add (the common two-array loop scales once for two bases);
/// then each add becomes a scaled `lea` and the scaling dies. A `lea`
/// selection already emitted over the scaled value absorbs the
/// scaling the same way.
pub fn fold_scaled_adds(f: &mut MFunction, isa: &'static dyn TargetIsa) -> bool {
    // Every non-definition use site of each vreg, plus the set of
    // vregs used somewhere a scaled lea cannot rewrite (branch
    // arguments, fixed-register pins).
    let mut use_sites: HashMap<VReg, Vec<(usize, usize)>> = HashMap::new();
    let mut poisoned: HashSet<VReg> = HashSet::new();
    for (bi, block) in f.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            for (oi, op) in inst.ops.iter().enumerate() {
                match op {
                    Operand::Reg(Reg::V(v)) => {
                        if !operand_is_def(isa, inst, oi) {
                            use_sites.entry(*v).or_default().push((bi, ii));
                        }
                    }
                    Operand::FixedReg(Reg::V(v), _) => {
                        poisoned.insert(*v);
                    }
                    Operand::Mem(m) => {
                        // Memory uses are recorded as sites like any
                        // other: a `lea` over the scaled value (as base
                        // or index) can absorb the scaling (below), and
                        // any other memory use fails its site check.
                        for r in [m.base, m.index] {
                            if let Some(Reg::V(v)) = r {
                                use_sites.entry(v).or_default().push((bi, ii));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(branch) = &inst.branch {
                for args in &branch.args {
                    for &v in args {
                        poisoned.insert(v);
                    }
                }
            }
        }
    }

    struct Rewrite {
        at: (usize, usize),
        dst: VReg,
        base: VReg,
        index: VReg,
        scale: u8,
        disp: i64,
        scale_at: (usize, usize),
    }
    let mut rewrites: Vec<Rewrite> = Vec::new();
    // An add location can be rewritten by only one candidate: when
    // both operands are scaled results, the loser's lea would use
    // the winner's scaled operand as its base while the winner's
    // scaling instruction is deleted -- a dangling use.
    let mut claimed: HashSet<(usize, usize)> = HashSet::new();
    for (bi, block) in f.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let Some((scaled, source, scale)) = isa.scaled_index(inst) else { continue };
            if scale == 0 || poisoned.contains(&scaled) {
                continue;
            }
            let Some(sites) = use_sites.get(&scaled) else { continue };
            if sites.is_empty() {
                continue;
            }
            let mut pending: Vec<Rewrite> = Vec::new();
            let mut ok = true;
            for &(ubi, uii) in sites {
                if claimed.contains(&(ubi, uii)) {
                    ok = false;
                    break;
                }
                if pending.iter().any(|r: &Rewrite| r.at == (ubi, uii)) {
                    continue;
                }
                let site = &f.blocks[ubi].insts[uii];
                let rewrite = if let Some((dst, a, b)) = isa.address_add(site) {
                    let base = if a == scaled && b != scaled {
                        b
                    } else if b == scaled && a != scaled {
                        a
                    } else {
                        ok = false;
                        break;
                    };
                    Rewrite {
                        at: (ubi, uii),
                        dst,
                        base,
                        index: source,
                        scale,
                        disp: 0,
                        scale_at: (bi, ii),
                    }
                } else if site.width == Width::W64 {
                    // Selection already emits some adds as a `lea`
                    // (`base + scaled`): absorb the scaling into that
                    // lea's index instead (the roles swap when the
                    // scaled value is the base). A lea that already
                    // carries a scale keeps its one scaling.
                    let Some(expr) = isa.addr_expr(site) else {
                        ok = false;
                        break;
                    };
                    let (base, index) = match (expr.base, expr.index) {
                        (Reg::V(base), Some(Reg::V(idx))) if expr.scale == 0 && idx == scaled && base != scaled => (base, source),
                        (Reg::V(old_base), Some(Reg::V(idx))) if expr.scale == 0 && old_base == scaled && idx != scaled => (idx, source),
                        _ => {
                            ok = false;
                            break;
                        }
                    };
                    Rewrite {
                        at: (ubi, uii),
                        dst: expr.dst,
                        base,
                        index,
                        scale,
                        disp: expr.disp,
                        scale_at: (bi, ii),
                    }
                } else {
                    ok = false;
                    break;
                };
                pending.push(rewrite);
            }
            if ok {
                claimed.extend(pending.iter().map(|r| r.at));
                rewrites.extend(pending);
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }

    let delete_set: HashSet<(usize, usize)> = rewrites.iter().map(|r| r.scale_at).collect();
    for rewrite in rewrites {
        let loc = f.blocks[rewrite.at.0].insts[rewrite.at.1].loc;
        let mut inst = MInst::new(
            isa.lea_op(),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(rewrite.dst)),
                Operand::Mem(MemOperand {
                    base: Some(Reg::V(rewrite.base)),
                    index: Some(Reg::V(rewrite.index)),
                    scale: rewrite.scale,
                    disp: rewrite.disp,
                    sym: None,
                })
            ],
        );
        inst.loc = loc;
        f.blocks[rewrite.at.0].insts[rewrite.at.1] = inst;
    }
    for (bi, block) in f.blocks.iter_mut().enumerate() {
        block.insts = std::mem::take(&mut block.insts)
            .into_iter()
            .enumerate()
            .filter_map(|(ii, inst)| (!delete_set.contains(&(bi, ii))).then_some(inst))
            .collect();
    }
    true
}

/// Every use of a virtual register: `None` when a use cannot become
/// part of a memory operand, otherwise all of its memory-base sites.
type VRegUses = HashMap<VReg, Option<Vec<MemUse>>>;

/// A pure address computation at its `(block, inst)` site.
type AddrCandidate = ((usize, usize), AddrExpr);

/// Every use of every virtual register, plus the instructions that are
/// pure address computations. A `None` entry records a use that cannot
/// become part of a memory operand (a branch argument, a call argument,
/// a symbol-based memory reference, ...).
fn collect(f: &MFunction, isa: &'static dyn TargetIsa) -> (VRegUses, Vec<AddrCandidate>) {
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
                            let site = (m.sym.is_none() && m.index != Some(Reg::V(v))).then_some(MemUse { block: bi, inst: ii, opnd: oi });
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

/// Sibling tail calls: a direct call immediately followed by the
/// frame epilogue and a return becomes teardown plus `jmp sym`, so
/// the callee returns straight to our caller and this frame never
/// occupies the stack across the call. Runs after frame expansion,
/// which is what makes the epilogue insts available to move in
/// front of the jump.
///
/// The strict shape (`call` directly before the epilogue) excludes
/// every case the jump would break: stack-passed arguments are
/// wrapped in `sub rsp`/`add rsp` around the call, aggregate
/// results are unpacked after it, and a computed return value sits
/// between it and the return. Register arguments survive the
/// teardown because arg registers are caller-saved and the epilogue
/// only pops callee-saved registers (checked per call); Win64 is
/// excluded outright, since its shadow store lives in the frame
/// the teardown would dismantle.
pub fn tail_calls(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if isa.name() != "x86_64" || f.personality.is_some() || isa.abi().shadow_space() != 0 {
        return;
    }
    use crate::machine::OpId;
    use crate::x64::tables::{Op, op_id};
    // An argument may point into this frame (the address of a local
    // passed to the callee, sqlite3's `Walker w` being the type
    // specimen): tearing the frame down before the jump would leave
    // the callee reading its own frame over the dead local. Any
    // slot — user locals, spill slots, a variadic save area — means
    // such an address can exist, as does a dynamic alloca's
    // register-sized rsp subtraction. Slotless functions cannot
    // form a frame pointer at all (promoted allocas never escape),
    // so their arguments cannot dangle.
    if !f.frame.slots.is_empty() {
        return;
    }
    let rsp = crate::machine::Reg::P(crate::machine::PReg::gpr(crate::x64::regs::RSP));
    let has_dynamic_alloca = f.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.op == op_id(Op::SubRR)
            && matches!(inst.ops.first(), Some(Operand::Reg(r)) if *r == rsp)
            && matches!(inst.ops.get(1), Some(Operand::Reg(r)) if *r == rsp)
    });
    if has_dynamic_alloca {
        return;
    }
    let epi_len = if f.frame.frameless {
        0
    } else if f.frame.no_frame_pointer {
        usize::from(f.frame.stack_adjust > 0) + f.frame.saved_regs.len()
    } else if f.frame.saved_regs.is_empty() {
        2
    } else {
        f.frame.saved_regs.len() + 3
    };
    let reginfo = isa.reginfo();
    let eligible = |call: &MInst| {
        call.op == op_id(Op::Call)
            && call.eh_unwind.is_none()
            && call.ops.iter().any(|o| matches!(o, Operand::Sym(_)))
            && call.call_args.as_ref().is_some_and(|args| {
                args.iter().all(|p| !reginfo.info(*p).callee_saved && !f.frame.saved_regs.contains(p))
            })
    };
    let jmp_sym = |call: &MInst| {
        let sym = call.ops.iter().find_map(|o| match o {
            Operand::Sym(s) => Some(s.clone()),
            _ => None,
        });
        let mut jmp = call.clone();
        jmp.op = op_id(Op::JmpSym);
        jmp.ops = sym.into_iter().map(Operand::Sym).collect();
        jmp.call_args = None;
        jmp
    };
    for bi in 0..f.blocks.len() {
        let n = f.blocks[bi].insts.len();
        // Same-block shape: `call`, epilogue, `ret`.
        if n >= epi_len + 2 && f.blocks[bi].insts[n - 1].op == OpId::RET {
            let call_idx = n - 2 - epi_len;
            if eligible(&f.blocks[bi].insts[call_idx]) {
                let epilogue: Vec<MInst> = f.blocks[bi].insts[call_idx + 1..n - 1].to_vec();
                let jmp = jmp_sym(&f.blocks[bi].insts[call_idx]);
                let block = &mut f.blocks[bi];
                block.insts.truncate(call_idx);
                block.insts.extend(epilogue);
                block.insts.push(jmp);
                continue;
            }
        }
        // Cross-block shape: `call`, `jmp` to a return block whose
        // tail is the epilogue. The return block stays for any other
        // predecessor; this path just tears down before jumping.
        if n >= 2 && f.blocks[bi].insts[n - 1].op == OpId::JMP {
            let Some(info) = f.blocks[bi].insts[n - 1].branch.clone() else { continue };
            let Some(&ret_block) = info.targets.first() else { continue };
            let rinsts = &f.blocks[ret_block as usize].insts;
            // The return block must be exactly epilogue + RET: any
            // other inst (materializing a constant return, say)
            // means the call's result does not flow straight to the
            // return, and jumping to the callee would skip work the
            // continuation still owes.
            if rinsts.len() != epi_len + 1 || rinsts.last().is_none_or(|i| i.op != OpId::RET) {
                continue;
            }
            if eligible(&f.blocks[bi].insts[n - 2]) {
                let epilogue: Vec<MInst> = rinsts[rinsts.len() - 1 - epi_len..rinsts.len() - 1].to_vec();
                let jmp = jmp_sym(&f.blocks[bi].insts[n - 2]);
                let block = &mut f.blocks[bi];
                block.insts.truncate(n - 2);
                block.insts.extend(epilogue);
                block.insts.push(jmp);
            }
        }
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
