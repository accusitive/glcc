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
use crate::machine::{AddrExpr, BlockId, MFunction, MemOperand, MInst, Operand, Reg, VReg, Width};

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

/// Sink pure address bumps below the memory operations that use their
/// source.
///
/// Selection emits `p + 2` (the next iteration's pointer, say) before
/// the load through `p` itself, because that is the MIR order. The
/// bump's live range then overlaps the load's, so the allocator cannot
/// give the bump the same register as `p`: every copy pays a
/// `mov bump, p; add bump, 2` plus the edge copy into the next block's
/// parameter instead of one in-place `add`. The bump is pure, so it
/// can sink below flag-neutral loads and stores that read its source
/// (never past a use of its result, a redefinition of a source, or any
/// other instruction), ending the source's live range at its last
/// memory use and letting the allocator share the register.
pub fn sink_address_bumps(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if f.blocks.iter().any(|b| b.insts.iter().any(|i| i.asm.is_some())) {
        return;
    }
    for block in &mut f.blocks {
        loop {
            let mut moved = false;
            let mut i = 0;
            while i < block.insts.len() {
                let Some(expr) = isa.addr_expr(&block.insts[i]) else {
                    i += 1;
                    continue;
                };
                let mut sources: Vec<VReg> = Vec::new();
                if let Reg::V(v) = expr.base {
                    sources.push(v);
                }
                if let Some(Reg::V(v)) = expr.index {
                    sources.push(v);
                }
                if sources.is_empty() {
                    i += 1;
                    continue;
                }
                let mut last = i;
                let mut crosses_source_use = false;
                for j in i + 1..block.insts.len() {
                    let inst = &block.insts[j];
                    if !crossable_memory(isa, inst) {
                        break;
                    }
                    let defs: Vec<VReg> = inst.ops.iter().enumerate().filter_map(|(k, op)| match op {
                        Operand::Reg(Reg::V(v)) if operand_is_def(isa, inst, k) => Some(*v),
                        _ => None,
                    }).collect();
                    if defs.contains(&expr.dst) || sources.iter().any(|s| defs.contains(s)) || inst_uses_vreg(isa, inst, expr.dst) {
                        break;
                    }
                    if inst.ops.iter().any(|op| matches!(op, Operand::Mem(m) if mem_names(m, &sources))) {
                        crosses_source_use = true;
                    }
                    last = j;
                }
                if last > i && crosses_source_use {
                    let inst = block.insts.remove(i);
                    block.insts.insert(last, inst);
                    moved = true;
                    i = last + 1;
                } else {
                    i += 1;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

/// Whether `inst` is a plain load/store the bump sink may cross: a
/// memory operation that neither branches, calls, nor touches flags
/// (crossing a flag op could reorder its flags against a consumer).
fn crossable_memory(isa: &'static dyn TargetIsa, inst: &MInst) -> bool {
    if inst.op.is_pseudo()
        || inst.branch.is_some()
        || inst.asm.is_some()
        || inst.eh_unwind.is_some()
        || inst.jump_table.is_some()
        || inst.call_args.is_some()
        || isa.opcodes().spec(inst.op).flags.call
        || isa.op_accesses_flags(inst.op)
    {
        return false;
    }
    isa.is_memory_op(inst.op) || (!isa.is_pure_materialize_op(inst.op) && inst.ops.iter().any(|op| matches!(op, Operand::Mem(_))))
}

fn inst_uses_vreg(isa: &'static dyn TargetIsa, inst: &MInst, v: VReg) -> bool {
    inst.ops.iter().enumerate().any(|(k, op)| match op {
        Operand::Reg(Reg::V(u)) => *u == v && !operand_is_def(isa, inst, k),
        Operand::FixedReg(Reg::V(u), _) => *u == v,
        _ => false,
    }) || inst.ops.iter().any(|op| matches!(op, Operand::Mem(m) if mem_names(m, &[v])))
}

fn mem_names(m: &MemOperand, vs: &[VReg]) -> bool {
    [m.base, m.index].iter().flatten().any(|r| matches!(r, Reg::V(v) if vs.contains(v)))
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
            if inst.op == crate::machine::OpId::MOVE || inst.op == crate::machine::OpId::RELOAD {
                if let [Operand::Reg(Reg::P(dst)), Operand::Reg(Reg::P(src))] = &inst.ops[..] {
                    if dst.class == crate::machine::RegClass::Vec && src.class == crate::machine::RegClass::Vec {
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
                }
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
                || (i.op.is_pseudo()
                    && !matches!(i.op, OpId::MOVE | OpId::SPILL | OpId::RELOAD | OpId::RET | OpId::JMP | OpId::NOP | OpId::UNREACHABLE))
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
            let candidate = (inst.op == OpId::MOVE || inst.op == OpId::RELOAD || isa.is_pure_materialize_op(inst.op))
                && inst.branch.is_none()
                && inst.call_args.is_none()
                && inst.eh_unwind.is_none()
                && inst.jump_table.is_none();
            let dead = candidate
                && matches!(&inst.ops[..], [Operand::Reg(Reg::P(p)), ..] if *p != frame_ptr && *p != stack_ptr && !live[idx(*p)]);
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
            for (k, op) in inst.ops.iter().enumerate() {
                match op {
                    Operand::Reg(Reg::P(p)) if *p == dst => {
                        if b == bi && j == i && k == 0 {
                            continue;
                        }
                        if b != bi || j <= i {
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
            let redundant = isa.self_test_reg(&block.insts[i]).is_some_and(|reg| {
                block.insts[i].width == block.insts[i - 1].width && isa.self_test_flags(&block.insts[i - 1]) == Some(reg)
            });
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

/// Fold a load into its only consumer's memory operand.
///
/// Lowering and selection keep `%v = load %addr; %r = add %s, %v` as
/// two instructions, but x86 can read the source straight from memory
/// (`add (%addr), dst`). A load folded this way disappears entirely,
/// which is one fewer instruction and one fewer live register. Only a
/// load immediately followed by its single use is folded, so the access
/// stays exactly where it was.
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
            let consumer = &mut block.insts[i + 1];
            let slot = isa.memory_source_slot(consumer);
            let source_width = isa.memory_source_width(consumer);
            let foldable = slot.is_some_and(|slot| {
                source_width == width && matches!(consumer.ops.get(slot), Some(Operand::Reg(Reg::V(v))) if *v == result)
            });
            if !foldable {
                i += 1;
                continue;
            }
            consumer.ops[slot.expect("checked")] = Operand::Mem(mem);
            block.insts.remove(i);
            i += 1;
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
/// then each add becomes a scaled `lea` and the scaling dies.
fn fold_scaled_adds(f: &mut MFunction, isa: &'static dyn TargetIsa) -> bool {
    // Every non-definition use site of each vreg, plus the set of
    // vregs used somewhere a scaled lea cannot rewrite (memory
    // operands, branch arguments, fixed-register pins).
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
                        for r in [m.base, m.index] {
                            if let Some(Reg::V(v)) = r {
                                poisoned.insert(v);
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
                let Some((dst, a, b)) = isa.address_add(&f.blocks[ubi].insts[uii]) else {
                    ok = false;
                    break;
                };
                let base = if a == scaled && b != scaled {
                    b
                } else if b == scaled && a != scaled {
                    a
                } else {
                    ok = false;
                    break;
                };
                if claimed.contains(&(ubi, uii)) {
                    ok = false;
                    break;
                }
                if pending.iter().any(|r: &Rewrite| r.at == (ubi, uii)) {
                    continue;
                }
                pending.push(Rewrite { at: (ubi, uii), dst, base, index: source, scale, scale_at: (bi, ii) });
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
                    disp: 0,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{MemOperand, RegClass};
    use crate::x64::tables::{Op, op_id};
    use crate::x64::X64_ISA;

    fn vreg(n: u32) -> Operand {
        Operand::Reg(Reg::V(VReg(n)))
    }

    fn mem(base: u32) -> Operand {
        Operand::Mem(MemOperand {
            base: Some(Reg::V(VReg(base))),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        })
    }

    fn bump(dst: u32, src: u32) -> MInst {
        MInst::new(op_id(Op::AddI), Width::W64, smallvec::smallvec![vreg(dst), vreg(src), Operand::Imm(2)])
    }

    fn one_block(insts: Vec<MInst>) -> MFunction {
        let mut block = crate::machine::MBlock::default();
        block.insts = insts;
        MFunction {
            name: "t".into(),
            local: true,
            weak: false,
            blocks: vec![block],
            frame: Default::default(),
            num_vregs: 0,
            vreg_class: vec![RegClass::Gpr; 8],
            value_slots: Vec::new(),
            personality: None,
            eh_type_table: Vec::new(),
            refptrs: Vec::new(),
        }
    }

    fn ops(f: &MFunction) -> Vec<crate::machine::OpId> {
        f.blocks[0].insts.iter().map(|i| i.op).collect()
    }

    #[test]
    fn bump_sinks_below_load_and_store_through_its_source() {
        // `v1 = v0 + 2; v2 = load (v0); store v2 -> (v3)`: the bump
        // crosses both memory ops, so v0 dies at the load and the
        // allocator can share its register with v1.
        let load = MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![vreg(2), mem(0)]);
        let store = MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![mem(3), vreg(2)]);
        let mut f = one_block(vec![bump(1, 0), load, store]);
        sink_address_bumps(&mut f, &X64_ISA);
        assert_eq!(ops(&f), vec![op_id(Op::Load), op_id(Op::Store), op_id(Op::AddI)]);
    }

    #[test]
    fn bump_never_crosses_a_use_of_its_result() {
        // The load addresses through the bump itself: sinking would
        // read the un-bumped pointer, so nothing moves.
        let load = MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![vreg(2), mem(1)]);
        let mut f = one_block(vec![bump(1, 0), load]);
        sink_address_bumps(&mut f, &X64_ISA);
        assert_eq!(ops(&f), vec![op_id(Op::AddI), op_id(Op::Load)]);
    }

    #[test]
    fn bump_stays_put_without_a_source_memory_use() {
        // No memory op reads the source, so sinking buys nothing.
        let load = MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![vreg(2), mem(3)]);
        let mut f = one_block(vec![bump(1, 0), load]);
        sink_address_bumps(&mut f, &X64_ISA);
        assert_eq!(ops(&f), vec![op_id(Op::AddI), op_id(Op::Load)]);
    }
}
