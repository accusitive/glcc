//! Post-RA list scheduling within basic blocks.
//!
//! Selection emits instructions in program order; a block's
//! independent operations (a load feeding a multiply, address bumps
//! for the next iteration) sit wherever the lowering put them. This pass
//! reorders each straight-line segment onto its critical path:
//! ready instructions issue at the earliest cycle their producers'
//! latencies allow, longest-path-first. It is deliberately
//! conservative — everything the reorder could disturb is a barrier
//! or a dependency edge:
//!
//! - Register RAW/WAR/WAW dependencies (physical registers, from the
//!   opcode table's def/use slots, calls' clobber lists included).
//! - Memory order: loads, stores, and spill traffic keep their
//!   relative order (chain edges, zero latency).
//! - Barriers stay put and split segments: calls, branches, jump
//!   tables, unwind sites, and any instruction that reads or writes
//!   flags (`op_accesses_flags`) — a flag consumer must not drift
//!   from its setter, so scheduling never crosses one.
//!
//! Priorities are critical-path heights under the target's latency
//! model (`op_latency`); issue width is unbounded, which models the
//! out-of-order cores these targets run on well enough for latency
//! hiding. Functions containing inline asm are skipped wholesale
//! (its templates name registers directly).

use std::collections::HashMap;

use crate::isa::TargetIsa;
use crate::machine::{MFunction, MInst, OpId, Operand, PReg, Reg};
use crate::peephole::inst_regs;

pub fn schedule(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if std::env::var_os("GLCC_NATIVE_NO_SCHED").is_some() {
        return;
    }
    if f.blocks.iter().any(|b| b.insts.iter().any(|i| i.asm.is_some())) {
        return;
    }
    for block in &mut f.blocks {
        schedule_block(block, isa);
    }
}

fn is_barrier(isa: &'static dyn TargetIsa, inst: &MInst) -> bool {
    if inst.op.is_pseudo() {
        // Framework copies and spill traffic schedule by their
        // register/memory dependencies like any other instruction;
        // control pseudos (ret/jmp/trap) end the segment.
        return !matches!(inst.op, OpId::MOVE | OpId::RELOAD | OpId::SPILL | OpId::NOP);
    }
    inst.branch.is_some()
        || inst.jump_table.is_some()
        || inst.eh_unwind.is_some()
        || inst.call_args.is_some()
        || isa.opcodes().spec(inst.op).flags.call
        || isa.op_accesses_flags(inst.op)
}

fn is_memory(isa: &'static dyn TargetIsa, inst: &MInst) -> bool {
    // Opcode-based memory ops, spill traffic, and — crucially — any
    // instruction carrying a memory operand after load folding: a
    // folded load (`mulsd (%rax), %xmm0`) accesses memory even
    // though its opcode is arithmetic, and must keep its place in
    // the memory order relative to stores. Pure materializations
    // (lea) carry a memory operand without touching memory. Spill
    // traffic is a `MOVE` naming a spill slot, not a memory operand,
    // so it needs recognizing by its `Reg::Spill` operands.
    inst.op == OpId::RELOAD
        || inst.op == OpId::SPILL
        || isa.is_memory_op(inst.op)
        || inst.ops.iter().any(touches_spill_slot)
        || (!isa.is_pure_materialize_op(inst.op) && inst.ops.iter().any(|op| matches!(op, Operand::Mem(_))))
}

fn touches_spill_slot(op: &Operand) -> bool {
    match op {
        Operand::Reg(Reg::Spill(_)) | Operand::FixedReg(Reg::Spill(_), _) => true,
        Operand::Mem(m) => matches!(m.base, Some(Reg::Spill(_))) || matches!(m.index, Some(Reg::Spill(_))),
        _ => false,
    }
}

fn schedule_block(block: &mut crate::machine::MBlock, isa: &'static dyn TargetIsa) {
    let frame_ptr = isa.reginfo().frame_ptr;
    let insts = std::mem::take(&mut block.insts);
    let mut out: Vec<MInst> = Vec::with_capacity(insts.len());
    let mut segment: Vec<MInst> = Vec::new();
    for inst in insts {
        if is_barrier(isa, &inst) {
            schedule_segment(&mut segment, isa, frame_ptr);
            out.append(&mut segment);
            out.push(inst);
        } else {
            segment.push(inst);
        }
    }
    schedule_segment(&mut segment, isa, frame_ptr);
    out.extend(segment);
    block.insts = out;
}

/// One straight-line run with no barriers: reorder `segment` in place.
fn schedule_segment(segment: &mut Vec<MInst>, isa: &'static dyn TargetIsa, frame_ptr: PReg) {
    let n = segment.len();
    if n < 2 {
        return;
    }
    // Dependency edges pred -> succ with operand latency. Edges only
    // go forward in program order, so index order is a topo order.
    let mut edges: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let add_edge = |edges: &mut Vec<Vec<(usize, u8)>>, from: usize, to: usize, lat: u8| {
        if let Some(e) = edges[from].iter_mut().find(|e| e.0 == to) {
            e.1 = e.1.max(lat);
        } else {
            edges[from].push((to, lat));
        }
    };

    // Physical register identity is its dense index in the target's
    // register info (PReg itself is not hashable).
    let reginfo = isa.reginfo();
    let mut last_writer: HashMap<usize, usize> = HashMap::new();
    let mut last_readers: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut prev_mem: Option<usize> = None;
    for i in 0..n {
        let inst = &segment[i];
        let (defs, uses) = inst_regs(isa, inst, frame_ptr);
        let uses: Vec<usize> = uses.iter().map(|p| reginfo.preg_index(*p)).collect();
        let defs: Vec<usize> = defs.iter().map(|p| reginfo.preg_index(*p)).collect();
        // RAW: a read must follow the last write before it.
        for u in &uses {
            if let Some(&w) = last_writer.get(u) {
                let lat = isa.op_latency(segment[w].op);
                add_edge(&mut edges, w, i, lat);
            }
        }
        // WAR/WAW: a write must follow the reads and the write it
        // overwrites. Order-only: zero latency.
        for d in &defs {
            if let Some(readers) = last_readers.get(d) {
                for &r in readers {
                    if r != i {
                        add_edge(&mut edges, r, i, 0);
                    }
                }
            }
            if let Some(&w) = last_writer.get(d)
                && w != i
            {
                add_edge(&mut edges, w, i, 0);
            }
        }
        // Memory ops keep their relative order.
        if is_memory(isa, inst) {
            if let Some(p) = prev_mem {
                add_edge(&mut edges, p, i, 0);
            }
            prev_mem = Some(i);
        }
        for u in &uses {
            last_readers.entry(*u).or_default().push(i);
        }
        for d in &defs {
            last_writer.insert(*d, i);
            last_readers.remove(d);
        }
    }

    // Critical-path height: longest latency-weighted path to a sink.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        for &(succ, lat) in &edges[i] {
            height[i] = height[i].max(lat as u32 + height[succ]);
        }
    }
    let mut succ_count: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, succs) in edges.iter().enumerate() {
        for &(succ, _) in succs {
            succ_count[succ].push(i);
        }
    }

    // Greedy list scheduling: among instructions whose producers are
    // scheduled, issue the one that can go earliest (then the
    // longest critical path, then program order for stability).
    let mut cycle = vec![0i64; n];
    let mut ready_at = vec![0i64; n];
    let mut pending = n; // unscheduled count, for the loop bound
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut done = vec![false; n];
    while pending > 0 {
        let mut best: Option<usize> = None;
        for i in 0..n {
            if done[i] || !succ_count[i].iter().all(|&p| done[p]) {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => (ready_at[i], std::cmp::Reverse(height[i]), i) < (ready_at[b], std::cmp::Reverse(height[b]), b),
            };
            if better {
                best = Some(i);
            }
        }
        let i = best.expect("segment DAG is acyclic (edges go forward)");
        cycle[i] = ready_at[i];
        done[i] = true;
        pending -= 1;
        order.push(i);
        for &(succ, lat) in &edges[i] {
            ready_at[succ] = ready_at[succ].max(cycle[i] + lat as i64);
        }
    }

    // Reorder the segment's instructions into `order`.
    let old: Vec<MInst> = std::mem::take(segment);
    let mut slots: Vec<Option<MInst>> = old.into_iter().map(Some).collect();
    segment.extend(order.iter().map(|&i| slots[i].take().expect("each inst scheduled once")));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{MemOperand, Operand, Reg, RegClass, Width};
    use crate::x64::X64_ISA;
    use crate::x64::tables::{Op, op_id};

    fn pregpr(hw: u8) -> PReg {
        PReg { hw, class: RegClass::Gpr }
    }
    fn prexmm(hw: u8) -> PReg {
        PReg { hw, class: RegClass::Vec }
    }
    fn mem(base: PReg) -> Operand {
        Operand::Mem(MemOperand {
            base: Some(Reg::P(base)),
            index: None,
            scale: 1,
            disp: 0,
            sym: None,
        })
    }
    fn reg(p: PReg) -> Operand {
        Operand::Reg(Reg::P(p))
    }

    fn one_block(insts: Vec<MInst>) -> MFunction {
        let block = crate::machine::MBlock { insts, ..Default::default() };
        MFunction {
            name: "t".into(),
            local: true,
            weak: false,
            blocks: vec![block],
            frame: Default::default(),
            num_vregs: 0,
            vreg_class: Vec::new(),
            value_slots: Vec::new(),
            personality: None,
            eh_type_table: Vec::new(),
            refptrs: Vec::new(),
        }
    }

    /// A load folded into an FP arithmetic operand (`mulsd (%rax),
    /// %xmm0`) accesses memory even though its opcode is arithmetic:
    /// the scheduler must keep it after the preceding store to the
    /// same address, however attractive its critical path is.
    #[test]
    fn folded_load_stays_after_store() {
        let rax = pregpr(0);
        let xmm0 = prexmm(0);
        let xmm1 = prexmm(1);
        let store = MInst::new(op_id(Op::MovsdS), Width::W64, smallvec::smallvec![mem(rax), reg(xmm1)]);
        let mul = MInst::new(op_id(Op::MulSD), Width::W64, smallvec::smallvec![reg(xmm0), reg(xmm0), mem(rax)]);
        let add1 = MInst::new(op_id(Op::AddSD), Width::W64, smallvec::smallvec![reg(xmm0), reg(xmm0), reg(xmm0)]);
        let add2 = MInst::new(op_id(Op::AddSD), Width::W64, smallvec::smallvec![reg(xmm0), reg(xmm0), reg(xmm0)]);
        let mut f = one_block(vec![store, mul, add1, add2]);
        schedule(&mut f, &X64_ISA);
        let ops: Vec<OpId> = f.blocks[0].insts.iter().map(|i| i.op).collect();
        let pos = |op: OpId| ops.iter().position(|&o| o == op).expect("op present");
        assert!(pos(op_id(Op::MovsdS)) < pos(op_id(Op::MulSD)), "store must stay before the folded-memory mulsd: {ops:?}");
        // And the dependent adds stay after the multiply.
        assert_eq!(ops, vec![op_id(Op::MovsdS), op_id(Op::MulSD), op_id(Op::AddSD), op_id(Op::AddSD)]);
    }

    /// Spill traffic reaches the scheduler as `MOVE` naming a spill
    /// slot, with no register dependency between the store and the
    /// reload of the same slot: the reload must not drift ahead of
    /// the spill just because its use chain is tall.
    #[test]
    fn spill_reload_keeps_order() {
        let rax = pregpr(0);
        let rcx = pregpr(1);
        let rdx = pregpr(2);
        let rbx = pregpr(3);
        let rsi = pregpr(6);
        let spill_op = Operand::Reg(Reg::Spill(0));
        let mov = |dst: Operand, src: Operand| MInst::new(OpId::MOVE, Width::W64, smallvec::smallvec![dst, src]);
        let def_zero = mov(reg(rax), Operand::Imm(0));
        let spill = mov(spill_op.clone(), reg(rax));
        let kill = mov(reg(rax), Operand::Imm(1));
        let reload = mov(reg(rbx), spill_op);
        let use1 = mov(reg(rcx), reg(rbx));
        let use2 = mov(reg(rdx), reg(rcx));
        let use3 = mov(reg(rsi), reg(rdx));
        let mut f = one_block(vec![def_zero, spill, kill, reload, use1, use2, use3]);
        schedule(&mut f, &X64_ISA);
        let pos = |pred: &dyn Fn(&MInst) -> bool| f.blocks[0].insts.iter().position(pred).expect("inst present");
        let spill_pos = pos(&|i: &MInst| matches!(&i.ops[..], [Operand::Reg(Reg::Spill(_)), _]));
        let reload_pos = pos(&|i: &MInst| i.ops.first() == Some(&reg(rbx)));
        assert!(
            spill_pos < reload_pos,
            "spill store must stay before the reload of its slot: spill at {spill_pos}, reload at {reload_pos}"
        );
    }
}
