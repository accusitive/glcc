//! Register allocation over the machine IR, via `regalloc2`. The
//! adapter derives each instruction's operand list and constraints from
//! the target's opcode table, so targets never talk to the allocator
//! directly — they only describe their opcodes.

use regalloc2::{
    Allocation, Edit, Function as RaFunctionTrait, Inst as RaInst, InstRange, MachineEnv, Operand as RaOperand, OperandConstraint, OperandKind, OperandPos, PReg as RaPReg,
    PRegSet, RegClass as RaRegClass, RegallocOptions, VReg as RaVReg,
};
use smallvec::SmallVec;

use crate::isa::{Constraint, OpcodeTable, RegInfo, SlotKind, TargetIsa};
use crate::machine::{BlockId, MFunction, MInst, OpId, Operand, PReg, Reg, RegClass, VReg};

/// Run allocation over `f` and rewrite it in place: every virtual
/// register operand resolves to a physical register or spill slot, the
/// allocator's moves are interleaved, and its spill slots are appended
/// to the frame. User frame slots keep their indices.
///
/// A reload of a value the target can recompute (`lea sym(%rip)`, an
/// immediate) becomes that recomputation instead of a load from the
/// slot. This is what keeps long-lived hoisted addresses affordable.
pub fn allocate(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    if std::env::var_os("GLCC_RA_VERBOSE").is_some() {
        unsafe {
            let _ = log::set_logger_racy(&VERBOSE_LOGGER);
        }
        log::set_max_level(log::LevelFilter::Trace);
    }
    let env = machine_env(isa.reginfo());
    if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
        eprintln!("TRACE: regalloc2::run {}", f.name);
    }
    if let Some(path) = std::env::var_os("GLCC_RA_DUMP") {
        let mut printer = crate::printer::Printer::new();
        printer.function(f, isa);
        let _ = std::fs::write(&path, printer.finish());
    }
    let pin_live = live_entry_pins(f, isa);
    let remats = rematerializable_values(f, isa);
    let out = {
        let ra = Adapter::new(f, isa, &remats);
        let options = RegallocOptions {
            verbose_log: std::env::var("GLCC_RA_VERBOSE").is_ok_and(|v| v == "*" || f.name == v),
            validate_ssa: cfg!(debug_assertions) || std::env::var_os("GLCC_RA_VALIDATE").is_some(),
            ..Default::default()
        };
        match regalloc2::run(&ra, &env, &options) {
            Ok(out) => out,
            Err(e) => {
                if let Some(path) = std::env::var_os("GLCC_RA_DUMP") {
                    let mut printer = crate::printer::Printer::new();
                    printer.function(f, isa);
                    let _ = std::fs::write(&path, printer.finish());
                }
                panic!("regalloc2 failed on {}: {e:?}", f.name);
            }
        }
    };

    if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
        eprintln!("TRACE: regalloc2 done {}", f.name);
    }
    let reloads = remat_reloads(&out);
    let reginfo = isa.reginfo();
    let resolve = |alloc: Allocation| -> Reg {
        match alloc.kind() {
            regalloc2::AllocationKind::None => panic!("glcc native backend: unresolved allocation"),
            regalloc2::AllocationKind::Reg => {
                let preg = alloc.as_reg().expect("reg allocation");
                let class = match preg.class() {
                    regalloc2::RegClass::Int => crate::machine::RegClass::Gpr,
                    regalloc2::RegClass::Vector => crate::machine::RegClass::Vmx,
                    regalloc2::RegClass::Float => crate::machine::RegClass::Vec,
                };
                Reg::P(crate::machine::PReg { hw: preg.hw_enc() as u8, class })
            }
            regalloc2::AllocationKind::Stack => Reg::Spill(alloc.as_stack().expect("stack allocation").index() as u32),
        }
    };

    // Edits regalloc2 places after a block-ending branch implement the
    // successor block params' moves; on ISAs where the branch transfers
    // control immediately (all of ours), they must execute before it.
    let mut ends_in_branch = Vec::with_capacity(f.blocks.len());
    if std::env::var_os("GLCC_RA_DEBUG").is_some() {
        for (i, offs) in out.inst_alloc_offsets.iter().enumerate() {
            let end = out.inst_alloc_offsets.get(i + 1).map(|o| *o as usize).unwrap_or(out.allocs.len());
            let n = end - *offs as usize;
            let want = ra_operands_of(f, i);
            if n != want {
                let mut seen = 0usize;
                'outer: for b in &f.blocks {
                    for inst in &b.insts {
                        if seen == i {
                            eprintln!("RA DEBUG: inst {i} has {n} allocs but {want} operands: {:?}", inst);
                            break 'outer;
                        }
                        seen += 1;
                    }
                }
            }
        }
    }
    // Reserve the allocator's spill slots now, plus a few save slots
    // for reloads that need more scratch registers than the fixed
    // non-allocatable set provides (multi-operand inline asm, heavy
    // instructions). The spare slots are addressed by appending them
    // past the regular spill range.
    let spare_spill_base = out.num_spillslots as u32;
    let spare_count: u32 = if out.num_spillslots > 0 { 8 } else { 0 };
    f.frame.spill_start = f.frame.slots.len() as u32;
    for _ in 0..out.num_spillslots {
        f.frame.slots.push(crate::machine::Slot { size: 8, align: 8, offset: 0 });
    }
    // Spare save slots round-trip whole registers of any class,
    // including 128-bit vectors, so they are sized for the widest.
    for _ in 0..spare_count {
        f.frame.slots.push(crate::machine::Slot { size: 16, align: 16, offset: 0 });
    }
    let mut plans: Vec<Vec<MInst>> = {
        let ra = Adapter::new(f, isa, &remats);
        f.blocks
            .iter()
            .enumerate()
            .map(|(bi, _)| {
                ends_in_branch.push(f.blocks[bi].insts.last().is_some_and(|i| i.branch.is_some()));
                let mut insts = Vec::with_capacity(f.blocks[bi].insts.len());
                let seq_debug = std::env::var_os("GLCC_RA_SEQ").is_some();
                let items: Vec<_> = out.block_insts_and_edits(&ra, regalloc2::Block::new(bi)).collect();
                for (pos, item) in items.iter().enumerate() {
                    if seq_debug {
                        match item {
                            regalloc2::InstOrEdit::Inst(i) => eprintln!("RA SEQ b{bi}: inst {}", i.index()),
                            regalloc2::InstOrEdit::Edit(Edit::Move { from, to }) => {
                                eprintln!("RA SEQ b{bi}: edit {:?} -> {:?}", from, to)
                            }
                        }
                    }
                    match item {
                        regalloc2::InstOrEdit::Inst(i) => {
                            let i = *i;
                            let (mb, mi) = ra.inst_loc[i.index()];
                            let mut inst = f.blocks[mb as usize].insts[mi].clone();
                            let orig_ops = inst.ops.clone();
                            apply_allocs(&mut inst, out.inst_allocs(i), &resolve);
                            let mut post_insts: Vec<MInst> = Vec::new();
                            // Register-only encodings cannot name a
                            // spill slot: reload each spilled value
                            // into a reserved scratch register before
                            // the instruction and write it back after.
                            // (Defs that were not read reload dead
                            // bytes; the store side is what matters.)
                            if inst.op != OpId::MOVE && inst.op != OpId::ASM {
                                struct Group {
                                    slot: u32,
                                    regs: Vec<usize>,
                                    mems: Vec<(usize, bool)>,
                                    /// The pre-allocation vreg each reference
                                    /// came from, in the same order as the
                                    /// two lists above (regs first, then
                                    /// mems).
                                    vregs: Vec<Option<VReg>>,
                                    has_def: bool,
                                }
                                impl Group {
                                    fn remat_value(&self) -> Option<VReg> {
                                        let first = self.vregs.first().copied().flatten()?;
                                        self.vregs.iter().all(|v| *v == Some(first)).then_some(first)
                                    }
                                }
                                let defs = def_operands(isa, &inst);
                                let mut groups: Vec<Group> = Vec::new();
                                let mut add = |slot: u32, idx: usize, mem: Option<bool>, vreg: Option<VReg>| {
                                    let group = match groups.iter_mut().find(|g| g.slot == slot) {
                                        Some(g) => g,
                                        None => {
                                            groups.push(Group {
                                                slot,
                                                regs: Vec::new(),
                                                mems: Vec::new(),
                                                vregs: Vec::new(),
                                                has_def: false,
                                            });
                                            groups.last_mut().unwrap()
                                        }
                                    };
                                    match mem {
                                        Some(index) => group.mems.push((idx, index)),
                                        None => group.regs.push(idx),
                                    }
                                    group.vregs.push(vreg);
                                    group.has_def |= defs.get(idx).copied().unwrap_or(false);
                                };
                                for (idx, op) in inst.ops.iter().enumerate() {
                                    let orig = &orig_ops[idx];
                                    match op {
                                        Operand::Reg(Reg::Spill(s)) | Operand::FixedReg(Reg::Spill(s), _) => {
                                            let vreg = match orig {
                                                Operand::Reg(r) | Operand::FixedReg(r, _) => r.vreg(),
                                                _ => None,
                                            };
                                            add(*s, idx, None, vreg)
                                        }
                                        Operand::Mem(m) => {
                                            let orig = match orig {
                                                Operand::Mem(m) => Some(m),
                                                _ => None,
                                            };
                                            if let Some(Reg::Spill(s)) = m.base {
                                                add(s, idx, Some(false), orig.and_then(|m| m.base).and_then(Reg::vreg));
                                            }
                                            if let Some(Reg::Spill(s)) = m.index {
                                                add(s, idx, Some(true), orig.and_then(|m| m.index).and_then(Reg::vreg));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if !groups.is_empty() {
                                    let mut used: Vec<PReg> = Vec::new();
                                    for op in &inst.ops {
                                        match op {
                                            Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => used.push(*p),
                                            Operand::Mem(m) => {
                                                for r in [m.base, m.index] {
                                                    if let Some(Reg::P(p)) = r {
                                                        used.push(p);
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                    let scratches = scratch_registers(reginfo, &used, groups.len(), spare_spill_base, spare_count);
                                    if scratches.len() < groups.len() {
                                        panic!("glcc native backend: too many spilled operands in one instruction");
                                    }
                                    for (group, (scratch, save)) in groups.iter().zip(scratches.iter()) {
                                        let spill = Reg::Spill(group.slot);
                                        if let Some(save) = save {
                                            insts.push(MInst::new(
                                                OpId::MOVE,
                                                crate::machine::Width::W64,
                                                smallvec::smallvec![Operand::Reg(Reg::Spill(*save)), Operand::Reg(Reg::P(*scratch))],
                                            ));
                                        }
                                        // An address or constant recomputes
                                        // more cheaply than it reloads, and
                                        // the recomputation does not depend
                                        // on the slot. Only a group that only
                                        // reads the value qualifies; a
                                        // read-modify-write has to round-trip.
                                        let remat = match (save, group.has_def) {
                                            (None, false) => group.remat_value().and_then(|v| remats.get(&v)).cloned(),
                                            _ => None,
                                        };
                                        if let Some(mut remat) = remat {
                                            remat.ops[0] = Operand::Reg(Reg::P(*scratch));
                                            insts.push(remat);
                                        } else {
                                            insts.push(MInst::new(
                                                OpId::MOVE,
                                                crate::machine::Width::W64,
                                                smallvec::smallvec![Operand::Reg(Reg::P(*scratch)), Operand::Reg(spill)],
                                            ));
                                        }
                                        for &idx in &group.regs {
                                            inst.ops[idx] = Operand::Reg(Reg::P(*scratch));
                                        }
                                        for &(idx, is_index) in &group.mems {
                                            if let Operand::Mem(m) = &mut inst.ops[idx] {
                                                if is_index {
                                                    m.index = Some(Reg::P(*scratch));
                                                } else {
                                                    m.base = Some(Reg::P(*scratch));
                                                }
                                            }
                                        }
                                        // Only a definition writes the slot;
                                        // a read-only reload leaves it intact.
                                        if group.has_def {
                                            post_insts.push(MInst::new(
                                                OpId::MOVE,
                                                crate::machine::Width::W64,
                                                smallvec::smallvec![Operand::Reg(spill), Operand::Reg(Reg::P(*scratch))],
                                            ));
                                        }
                                        if let Some(save) = save {
                                            post_insts.push(MInst::new(
                                                OpId::MOVE,
                                                crate::machine::Width::W64,
                                                smallvec::smallvec![Operand::Reg(Reg::P(*scratch)), Operand::Reg(Reg::Spill(*save))],
                                            ));
                                        }
                                    }
                                }
                            }
                            // The asm pseudo-instruction renders its
                            // operands as register names, so an operand
                            // the allocator sent to a spill slot must
                            // round-trip through the scratch register:
                            // reload before, spill back after. (The
                            // encoder has no room to inject moves.)
                            if inst.op == OpId::ASM
                                && let Some(blob) = inst.asm.clone()
                            {
                                struct SpillGroup {
                                    slot: u32,
                                    slot_idx: usize,
                                    is_use: bool,
                                    is_def: bool,
                                    ops: Vec<usize>,
                                }
                                let mut groups: Vec<SpillGroup> = Vec::new();
                                let mut cursor = 0usize;
                                for (slot_idx, slot) in blob.slots.iter().enumerate() {
                                    let nops = blob.ops_of(slot);
                                    for k in 0..nops {
                                        let spill = match inst.ops[cursor + k] {
                                            Operand::Reg(Reg::Spill(s)) | Operand::FixedReg(Reg::Spill(s), _) => Some(s),
                                            _ => None,
                                        };
                                        let Some(spill) = spill else { continue };
                                        let (is_use, is_def) = if slot.is_use && slot.is_def { (k == 0, k == 1) } else { (slot.is_use, slot.is_def) };
                                        let idx = cursor + k;
                                        match groups.iter_mut().find(|g| g.slot == spill) {
                                            Some(group) => {
                                                group.is_use |= is_use;
                                                group.is_def |= is_def;
                                                group.ops.push(idx);
                                            }
                                            None => groups.push(SpillGroup {
                                                slot: spill,
                                                slot_idx,
                                                is_use,
                                                is_def,
                                                ops: vec![idx],
                                            }),
                                        }
                                    }
                                    cursor += nops;
                                }
                                let mut used: Vec<PReg> = blob.clobbers.iter().copied().chain(blob.slots.iter().filter_map(|s| s.pin)).collect();
                                for op in &inst.ops {
                                    match op {
                                        Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => used.push(*p),
                                        Operand::Mem(m) => {
                                            for r in [m.base, m.index] {
                                                if let Some(Reg::P(p)) = r {
                                                    used.push(p);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                // One scratch per spilled group, in the
                                // group's own register class: a spilled
                                // FPR/VMX operand must round-trip through
                                // an FPR/VMX scratch, not a GPR (the
                                // template renders the scratch's name).
                                // GPR groups keep the legacy order (fixed
                                // non-allocatable scratch first, then
                                // allocatable spares with saves).
                                let mut scratches: Vec<(PReg, Option<u32>)> = Vec::new();
                                let mut spare = 0u32;
                                for group in &groups {
                                    let class = blob.slots[group.slot_idx].class;
                                    let free = |p: &PReg, scratches: &Vec<(PReg, Option<u32>)>| !used.contains(p) && !scratches.iter().any(|(q, _)| q == p);
                                    let mut picked: Option<(PReg, Option<u32>)> = None;
                                    if class == crate::machine::RegClass::Gpr {
                                        if let Some(s) = reginfo.scratch[class as usize]
                                            && free(&s, &scratches)
                                        {
                                            picked = Some((s, None));
                                        }
                                        // Saved/restored allocatable spares next: fixed
                                        // scratches are only a last resort (and never the
                                        // hardwired zero, link, global-pointer, or thread
                                        // registers, whose clobbering corrupts live state).
                                        if picked.is_none() {
                                            for info in reginfo.pregs.iter().filter(|p| p.preg.class == class && p.allocatable) {
                                                if free(&info.preg, &scratches) {
                                                    if spare >= spare_count {
                                                        break;
                                                    }
                                                    picked = Some((info.preg, Some(spare_spill_base + spare)));
                                                    spare += 1;
                                                    break;
                                                }
                                            }
                                        }
                                        if picked.is_none() {
                                            for info in reginfo.pregs.iter().filter(|p| {
                                                p.preg.class == crate::machine::RegClass::Gpr && !p.allocatable && p.preg != reginfo.stack_ptr && p.preg != reginfo.frame_ptr && p.preg.hw != 0 && p.preg.hw != 1 && p.preg.hw != 3 && p.preg.hw != 4
                                            }) {
                                                if free(&info.preg, &scratches) {
                                                    picked = Some((info.preg, None));
                                                    break;
                                                }
                                            }
                                        }
                                    } else if let Some(s) = reginfo.scratch[class as usize]
                                        && free(&s, &scratches)
                                    {
                                        picked = Some((s, None));
                                    }
                                    if picked.is_none() {
                                        for info in reginfo.pregs.iter().filter(|p| p.preg.class == class && p.allocatable) {
                                            if free(&info.preg, &scratches) {
                                                if spare >= spare_count {
                                                    break;
                                                }
                                                picked = Some((info.preg, Some(spare_spill_base + spare)));
                                                spare += 1;
                                                break;
                                            }
                                        }
                                    }
                                    let Some(picked) = picked else {
                                        panic!("glcc native backend: more than one spilled inline-asm operand needs two scratch registers");
                                    };
                                    scratches.push(picked);
                                }
                                for (group, (scratch, save)) in groups.iter().zip(scratches.iter()) {
                                    let spill = Reg::Spill(group.slot);
                                    if let Some(save) = save {
                                        insts.push(MInst::new(
                                            OpId::MOVE,
                                            crate::machine::Width::W64,
                                            smallvec::smallvec![Operand::Reg(Reg::Spill(*save)), Operand::Reg(Reg::P(*scratch))],
                                        ));
                                    }
                                    if group.is_use {
                                        insts.push(MInst::new(
                                            OpId::MOVE,
                                            crate::machine::Width::W64,
                                            smallvec::smallvec![Operand::Reg(Reg::P(*scratch)), Operand::Reg(spill)],
                                        ));
                                    }
                                    for &idx in &group.ops {
                                        inst.ops[idx] = match inst.ops[idx] {
                                            Operand::FixedReg(_, pin) => Operand::FixedReg(Reg::P(*scratch), pin),
                                            _ => Operand::Reg(Reg::P(*scratch)),
                                        };
                                    }
                                    if group.is_def {
                                        post_insts.push(MInst::new(
                                            OpId::MOVE,
                                            crate::machine::Width::W64,
                                            smallvec::smallvec![Operand::Reg(spill), Operand::Reg(Reg::P(*scratch))],
                                        ));
                                    }
                                    if let Some(save) = save {
                                        post_insts.push(MInst::new(
                                            OpId::MOVE,
                                            crate::machine::Width::W64,
                                            smallvec::smallvec![Operand::Reg(Reg::P(*scratch)), Operand::Reg(Reg::Spill(*save))],
                                        ));
                                    }
                                }
                            }
                            insts.push(inst);
                            insts.extend(post_insts);
                        }
                        regalloc2::InstOrEdit::Edit(Edit::Move { from, to }) => {
                            let dst = resolve(*to);
                            let remat = match (dst, from.kind()) {
                                (Reg::P(_), regalloc2::AllocationKind::Stack) => {
                                    let slot = from.as_stack().expect("stack allocation").index();
                                    let next = items[pos + 1..].iter().find_map(|item| match item {
                                        regalloc2::InstOrEdit::Inst(i) => Some(i.index()),
                                        _ => None,
                                    });
                                    let v = next.and_then(|next| {
                                        let point = regalloc2::ProgPoint::before(RaInst::new(next));
                                        reload_vreg_at(&reloads, slot as u32, point)
                                    });
                                    v.and_then(|v| remats.get(&v)).cloned()
                                }
                                _ => None,
                            };
                            if let Some(mut remat) = remat {
                                remat.ops[0] = Operand::Reg(dst);
                                insts.push(remat);
                            } else {
                                insts.push(MInst::new(
                                    OpId::MOVE,
                                    crate::machine::Width::W64,
                                    smallvec::smallvec![Operand::Reg(dst), Operand::Reg(resolve(*from))],
                                ));
                            }
                        }
                    }
                }
                insts
            })
            .collect()
    };
    // The entry block's leading MOVEs are the ABI parameter pins. They
    // are one parallel move set and must be resolved before the call
    // argument moves (also plain MOVEs) are inserted, or a call that is
    // the entry block's first instruction would merge both sets.
    if let Some(first) = plans.get_mut(0) {
        resolve_entry_pins(first, isa, &pin_live);
    }
    // Insert call-argument moves: each call's register arguments go
    // into their ABI registers immediately before the call, as one
    // parallel-move set (a pin's destination may be another pin's
    // source). The moves' sources and targets are physical post-RA.
    let reginfo = isa.reginfo();
    let resolve_run = |pending: &mut Vec<(Reg, Reg)>| -> Vec<(Reg, Reg)> {
        resolve_parallel(pending, |src| {
            match reginfo.scratch[match src {
                Reg::P(p) => p.class as usize,
                _ => RegClass::Gpr as usize,
            }] {
                Some(p) => p,
                None => panic!("glcc native backend: no scratch register for call-arg move cycle"),
            }
        })
    };
    if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
        eprintln!("TRACE: inserting argmoves {}", f.name);
    }
    if std::env::var_os("GLCC_NO_ARGMOVES").is_none() {
        for plan in &mut plans {
            let mut out: Vec<MInst> = Vec::with_capacity(plan.len() + 8);
            for mut inst in plan.drain(..) {
                if let Some(pregs) = &inst.call_args {
                    let positions: Vec<usize> = inst.ops.iter().enumerate().filter_map(|(i, o)| matches!(o, Operand::Reg(Reg::P(_))).then_some(i)).collect();
                    let arg_positions = &positions[positions.len() - pregs.len()..];
                    let args: Vec<Reg> = arg_positions
                        .iter()
                        .map(|&i| match inst.ops[i] {
                            Operand::Reg(r) => r,
                            _ => unreachable!(),
                        })
                        .collect();
                    let mut pending: Vec<(Reg, Reg)> = Vec::new();
                    for (arg, preg) in args.iter().zip(pregs.iter()) {
                        if *arg != Reg::P(*preg) {
                            pending.push((Reg::P(*preg), *arg));
                        }
                    }
                    if pending.len() == 1 {
                        out.push(MInst::new(
                            OpId::MOVE,
                            crate::machine::Width::W64,
                            smallvec::smallvec![Operand::Reg(pending[0].0), Operand::Reg(pending[0].1)],
                        ));
                    } else if pending.len() > 1 {
                        for (dst, src) in resolve_run(&mut pending) {
                            out.push(MInst::new(
                                OpId::MOVE,
                                crate::machine::Width::W64,
                                smallvec::smallvec![Operand::Reg(dst), Operand::Reg(src)],
                            ));
                        }
                    }
                    // The moves above leave each argument in its ABI
                    // register; record that on the call itself. This matters
                    // for the indirect callee, whose encoding uses this
                    // operand as the branch target.
                    for (&pos, preg) in arg_positions.iter().zip(pregs.iter()) {
                        inst.ops[pos] = Operand::Reg(Reg::P(*preg));
                    }
                }
                out.push(inst);
            }
            *plan = out;
        }
        if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
            eprintln!("TRACE: argmoves done {}", f.name);
        }
    }

    for (bi, plan) in plans.into_iter().enumerate() {
        let block = &mut f.blocks[bi];
        if ends_in_branch[bi] {
            // Edits regalloc2 places after a block-ending branch
            // implement the successor block params' moves; on ISAs
            // where the branch transfers control immediately (all of
            // ours), they must execute before it.
            let branch_at = plan.iter().rposition(|i| i.branch.is_some()).expect("branch block keeps its branch");
            let mut ordered = plan;
            let branch = ordered.remove(branch_at);
            ordered.push(branch);
            block.insts = ordered;
        } else {
            block.insts = plan;
        }
    }

    // The spare save slots reserved above are only borrowed by
    // scratch reloads that run out of fixed scratch registers; most
    // functions with any spill never touch them. Drop the unused
    // ones (and remap the used ones down) so they don't inflate
    // every spilling function's frame by 8 * 16 bytes.
    if spare_count > 0 {
        let base = spare_spill_base;
        let mut used = vec![false; spare_count as usize];
        let mut mark = |r: &Reg| {
            if let Reg::Spill(s) = r
                && *s >= base
            {
                used[(*s - base) as usize] = true;
            }
        };
        for block in &f.blocks {
            for inst in &block.insts {
                for op in &inst.ops {
                    match op {
                        Operand::Reg(r) | Operand::FixedReg(r, _) => mark(r),
                        Operand::Mem(m) => {
                            for r in [m.base, m.index] {
                                if let Some(r) = &r {
                                    mark(r);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut remap = vec![0u32; spare_count as usize];
        let mut next = base;
        for (i, u) in used.iter().enumerate() {
            if *u {
                remap[i] = next;
                next += 1;
            }
        }
        let kept = (next - base) as usize;
        if kept < spare_count as usize {
            let mut rewrite = |r: &mut Reg| {
                if let Reg::Spill(s) = r
                    && *s >= base
                {
                    *s = remap[(*s - base) as usize];
                }
            };
            for block in &mut f.blocks {
                for inst in &mut block.insts {
                    for op in &mut inst.ops {
                        match op {
                            Operand::Reg(r) | Operand::FixedReg(r, _) => rewrite(r),
                            Operand::Mem(m) => {
                                if let Some(r) = &mut m.base {
                                    rewrite(r);
                                }
                                if let Some(r) = &mut m.index {
                                    rewrite(r);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            f.frame.slots.truncate(f.frame.spill_start as usize + base as usize + kept);
        }
    }

    if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
        eprintln!("TRACE: spillslots {} = {}", f.name, out.num_spillslots);
    }
    if std::env::var_os("GLCC_NATIVE_TRACE").is_some() {
        eprintln!("TRACE: writeback done {}", f.name);
    }
}

/// Pick scratch registers for spill reloads. Non-allocatable registers
/// are preferred; if more are needed, allocatable GPRs are borrowed and
/// their previous values saved in the spare spill slots (the second
/// element is that slot). `used` lists registers the instruction itself
/// pins or clobbers.
fn scratch_registers(reginfo: &crate::isa::RegInfo, used: &[PReg], count: usize, spare_base: u32, spare_count: u32) -> Vec<(PReg, Option<u32>)> {
    let mut out: Vec<(PReg, Option<u32>)> = Vec::new();
    fn claim(out: &mut Vec<(PReg, Option<u32>)>, used: &[PReg], preg: PReg, save: Option<u32>) {
        if !used.contains(&preg) && !out.iter().any(|(p, _)| *p == preg) {
            out.push((preg, save));
        }
    }
    // Allocatable spares (saved/restored around the reload) come
    // first: fixed encoder scratches can be clobbered by the
    // following instruction's own expansion. The fixed pool is
    // only a fallback, and never includes the hardwired zero,
    // link, global-pointer, or thread registers.
    let mut spare = 0u32;
    for preg in reginfo
        .pregs
        .iter()
        .filter(|p| p.preg.class == crate::machine::RegClass::Gpr && p.allocatable)
        .map(|p| p.preg)
    {
        if spare >= spare_count {
            break;
        }
        let before = out.len();
        claim(&mut out, used, preg, Some(spare_base + spare));
        if out.len() != before {
            spare += 1;
        }
        if out.len() >= count {
            return out;
        }
    }
    let mut fixed: Vec<PReg> = reginfo
        .pregs
        .iter()
        .filter(|p| p.preg.class == crate::machine::RegClass::Gpr && !p.allocatable && p.preg != reginfo.stack_ptr && p.preg != reginfo.frame_ptr && p.preg.hw != 0 && p.preg.hw != 1 && p.preg.hw != 3 && p.preg.hw != 4)
        .map(|p| p.preg)
        .collect();
    if let Some(scratch) = reginfo.scratch[crate::machine::RegClass::Gpr as usize]
        && let Some(pos) = fixed.iter().position(|p| *p == scratch)
    {
        fixed.swap(0, pos);
    }
    for preg in fixed {
        claim(&mut out, used, preg, None);
        if out.len() >= count {
            return out;
        }
    }
    out
}

/// Resolve a parallel move set into an ordered list. A move whose
/// destination no other pending move reads can run immediately; what
/// remains is one or more cycles, broken by parking the source of a
/// move that participates in a cycle in the class's scratch register.
/// The scratch register is never a destination, so each move is broken
/// at most once and the loop terminates.
fn resolve_parallel(pending: &mut Vec<(Reg, Reg)>, scratch_of: impl Fn(Reg) -> crate::machine::PReg) -> Vec<(Reg, Reg)> {
    let mut moves: Vec<(Reg, Reg)> = Vec::with_capacity(pending.len());
    // The scratch register currently holding a saved source, if any.
    // It must not be overwritten until the move that consumes it has
    // been emitted; the cycle it broke always unwinds first, so no
    // second save can be needed in between.
    let mut parked: Option<Reg> = None;
    loop {
        if let Some(i) = (0..pending.len()).find(|&i| {
            let (dst, _) = pending[i];
            matches!(dst, Reg::Spill(_)) || !pending.iter().enumerate().any(|(j, (_, src))| j != i && *src == dst)
        }) {
            let (dst, src) = pending.remove(i);
            if parked == Some(src) {
                parked = None;
            }
            moves.push((dst, src));
            continue;
        }
        if pending.is_empty() {
            break;
        }
        debug_assert!(parked.is_none(), "parallel move set needs a second scratch register");
        let i = (0..pending.len())
            .find(|&i| pending.iter().enumerate().any(|(j, (dst, _))| j != i && *dst == pending[i].1))
            .unwrap_or(0);
        let (dst, src) = pending[i];
        let scratch = Reg::P(scratch_of(src));
        moves.push((scratch, src));
        pending[i] = (dst, scratch);
        parked = Some(scratch);
    }
    moves
}

/// Liveness of each entry-block pin's destination vreg, in pin order:
/// a pin is live when its vreg is read by some non-defining operand
/// (or branch argument) anywhere in the function.
fn live_entry_pins(f: &MFunction, isa: &'static dyn TargetIsa) -> Vec<bool> {
    let Some(entry) = f.blocks.first() else { return Vec::new() };
    let mut pins: Vec<VReg> = Vec::new();
    for inst in &entry.insts {
        if inst.op != OpId::MOVE {
            break;
        }
        match (&inst.ops[0], &inst.ops[1]) {
            (Operand::Reg(Reg::V(v)), Operand::Reg(Reg::P(_))) => pins.push(*v),
            _ => break,
        }
    }
    let mut used: std::collections::HashSet<VReg> = std::collections::HashSet::new();
    for block in &f.blocks {
        for inst in &block.insts {
            let defs = def_operands(isa, inst);
            for (i, op) in inst.ops.iter().enumerate() {
                match op {
                    Operand::Reg(Reg::V(v)) | Operand::FixedReg(Reg::V(v), _) => {
                        if !defs.get(i).copied().unwrap_or(false) {
                            used.insert(*v);
                        }
                    }
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::V(v)) = r {
                                used.insert(v);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(b) = &inst.branch {
                for args in &b.args {
                    for v in args {
                        used.insert(*v);
                    }
                }
            }
        }
    }
    pins.iter().map(|v| used.contains(v)).collect()
}

/// The entry block's leading register-to-register MOVEs are the ABI
/// parameter pins: one pin's destination may be another pin's source,
/// so they must execute as the parallel move they semantically are.
/// (Call-argument moves are inserted separately, one resolved set per
/// call.)
fn resolve_entry_pins(plan: &mut Vec<MInst>, isa: &'static dyn TargetIsa, pin_live: &[bool]) {
    let reginfo = isa.reginfo();
    let resolve_run = |pending: &mut Vec<(Reg, Reg)>| -> Vec<(Reg, Reg)> {
        resolve_parallel(pending, |src| {
            match reginfo.scratch[match src {
                Reg::P(p) => p.class as usize,
                _ => RegClass::Gpr as usize,
            }] {
                Some(p) => p,
                None => panic!("glcc native backend: no scratch register for move cycle"),
            }
        })
    };

    // The pins are the leading run of reg-to-reg MOVEs.
    let mut raw: Vec<(Reg, Reg)> = Vec::new();
    let mut run_end = 0usize;
    while run_end < plan.len() && plan[run_end].op == OpId::MOVE {
        match (&plan[run_end].ops[0], &plan[run_end].ops[1]) {
            (Operand::Reg(dst), Operand::Reg(Reg::P(src))) => {
                raw.push((*dst, Reg::P(*src)));
                run_end += 1;
            }
            _ => break,
        }
    }
    // Several pins may share one destination register when all but
    // one of their parameters are dead (the allocator gave the dead
    // ranges the live one's register). Emitting a dead pin would
    // clobber the live incoming value, so within each contested
    // destination only the live parameter's pin survives; a live
    // self-move emits nothing but still claims the register. Without
    // liveness data, fall back to treating every self-move as the
    // claim. Self-moves themselves emit nothing.
    let mut keep = vec![true; raw.len()];
    if pin_live.len() == raw.len() {
        let mut groups: Vec<(Reg, Vec<usize>)> = Vec::new();
        for (i, (dst, _)) in raw.iter().enumerate() {
            match groups.iter_mut().find(|(d, _)| d == dst) {
                Some((_, idxs)) => idxs.push(i),
                None => groups.push((*dst, vec![i])),
            }
        }
        for (_, idxs) in &groups {
            if idxs.len() > 1 {
                let live = idxs.iter().copied().find(|&i| pin_live[i]);
                for &i in idxs {
                    keep[i] = Some(i) == live;
                }
            }
        }
    } else {
        let claimed: Vec<Reg> = raw.iter().filter_map(|(dst, src)| (*dst == *src).then_some(*dst)).collect();
        for (i, (dst, src)) in raw.iter().enumerate() {
            if dst != src && claimed.contains(dst) {
                keep[i] = false;
            }
        }
    }
    let mut pending: Vec<(Reg, Reg)> = raw
        .iter()
        .copied()
        .zip(keep.iter())
        .filter(|((dst, src), keep)| **keep && dst != src)
        .map(|(mv, _)| mv)
        .collect();
    if pending.len() >= 2 || pending.len() != raw.len() {
        let encoded: Vec<MInst> = resolve_run(&mut pending)
            .into_iter()
            .filter(|(dst, src)| dst != src)
            .map(|(dst, src)| MInst::new(OpId::MOVE, crate::machine::Width::W64, smallvec::smallvec![Operand::Reg(dst), Operand::Reg(src)]))
            .collect();
        let tail = plan.split_off(run_end);
        plan.clear();
        plan.extend(encoded);
        plan.extend(tail);
    }
}

/// Operand count regalloc2 saw for flattened inst `i` (debug aid).
fn ra_operands_of(f: &MFunction, i: usize) -> usize {
    f.blocks.iter().flat_map(|b| &b.insts).nth(i).map(ra_operand_count).unwrap_or(0)
}

fn ra_operand_count(inst: &MInst) -> usize {
    // What apply_allocs will map: every Reg::V in the operand list,
    // plus vreg bases/indices inside Mem operands.
    let mut n = 0usize;
    for op in &inst.ops {
        match op {
            Operand::Reg(Reg::V(_)) => n += 1,
            Operand::Mem(m) => {
                for r in [m.base, m.index] {
                    if matches!(r, Some(Reg::V(_))) {
                        n += 1;
                    }
                }
            }
            _ => {}
        }
    }
    n
}

/// Which operands of `inst` the allocator sees as definitions, in
/// operand-list positions. Mirrors `Adapter::collect_operands`.
fn def_operands(isa: &'static dyn TargetIsa, inst: &MInst) -> Vec<bool> {
    let mut defs = vec![false; inst.ops.len()];
    if inst.op == OpId::MOVE {
        defs[0] = true;
        return defs;
    }
    if inst.op.is_pseudo() {
        return defs;
    }
    let spec = isa.opcodes().spec(inst.op);
    if spec.flags.call {
        return defs;
    }
    for (i, slot) in spec.slots.iter().enumerate() {
        if i < defs.len() && slot.def {
            defs[i] = true;
        }
    }
    defs
}

/// Values the target can recompute instead of reloading from a spill
/// slot, keyed by vreg. Only values with exactly one definition qualify:
/// a merge block's parameter, or any value written twice, must reload.
fn rematerializable_values(f: &MFunction, isa: &'static dyn TargetIsa) -> std::collections::HashMap<VReg, MInst> {
    use std::collections::hash_map::Entry;
    let mut defs: std::collections::HashMap<VReg, Option<MInst>> = std::collections::HashMap::new();
    let mut note = |v: VReg, template: Option<MInst>| match defs.entry(v) {
        Entry::Vacant(e) => {
            e.insert(template);
        }
        Entry::Occupied(mut e) => *e.get_mut() = None,
    };
    for block in &f.blocks {
        for inst in &block.insts {
            let def = if inst.op == OpId::MOVE {
                match inst.ops[0] {
                    Operand::Reg(Reg::V(v)) => Some(v),
                    _ => None,
                }
            } else if inst.op.is_pseudo() {
                None
            } else {
                let spec = isa.opcodes().spec(inst.op);
                spec.slots.iter().zip(&inst.ops).find_map(|(slot, op)| match op {
                    Operand::Reg(Reg::V(v)) if slot.def => Some(*v),
                    _ => None,
                })
            };
            if let Some(v) = def {
                note(v, isa.rematerialize(inst));
            }
        }
    }
    defs.into_iter().filter_map(|(v, template)| Some((v, template?))).collect()
}

/// Spill-slot contents by program point, from the allocator's value
/// location metadata: `slot -> [(from, to, vreg)]`.
fn remat_reloads(out: &regalloc2::Output) -> std::collections::HashMap<u32, Vec<(regalloc2::ProgPoint, regalloc2::ProgPoint, VReg)>> {
    let mut map: std::collections::HashMap<u32, Vec<_>> = std::collections::HashMap::new();
    for &(label, from, to, alloc) in &out.debug_locations {
        if alloc.kind() != regalloc2::AllocationKind::Stack {
            continue;
        }
        if let Some(slot) = alloc.as_stack() {
            map.entry(slot.index() as u32).or_default().push((from, to, VReg(label)));
        }
    }
    map
}

/// The value a reload edit reads out of `slot` just before `point`.
/// The allocator's edits name only the allocation, so the value comes
/// from the location metadata; a slot reused by overlapping ranges is
/// ambiguous, and the edit then stays a plain load.
fn reload_vreg_at(reloads: &std::collections::HashMap<u32, Vec<(regalloc2::ProgPoint, regalloc2::ProgPoint, VReg)>>, slot: u32, point: regalloc2::ProgPoint) -> Option<VReg> {
    let mut found: Option<VReg> = None;
    for &(from, to, v) in reloads.get(&slot)? {
        if from <= point && point <= to {
            if found.is_some() {
                return None;
            }
            found = Some(v);
        }
    }
    found
}

fn apply_allocs(inst: &mut MInst, allocs: &[Allocation], resolve: &impl Fn(Allocation) -> Reg) {
    // Allocations arrive in the order regalloc2 saw operands; walk the
    // instruction rebuilding only the vreg operands in that order.
    let ops_snapshot: Vec<Operand> = inst.ops.to_vec();
    let mut next = 0usize;
    let mut map = |r: &mut Reg| {
        if let Reg::V(_) = *r {
            if next >= allocs.len() {
                panic!(
                    "glcc native backend: operand/alloc mismatch on opcode {:?} ops {:?} ({next} vreg operands, {} allocs)",
                    inst.op,
                    ops_snapshot,
                    allocs.len()
                );
            }
            *r = resolve(allocs[next]);
            next += 1;
        }
    };
    // Allocation order is collect_operands' order: every register
    // operand in ops order first, then the memory operands' bases
    // and indices (the generic path appends those after the slot
    // operands). The two orders coincide for [Reg, Mem] ops but
    // differ for [Mem, Reg] ones (the store-op RMW forms).
    for op in inst.ops.iter_mut() {
        if let Operand::Reg(r) | Operand::FixedReg(r, _) = op {
            map(r);
        }
    }
    for op in inst.ops.iter_mut() {
        if let Operand::Mem(m) = op {
            if let Some(base) = &mut m.base {
                map(base);
            }
            if let Some(index) = &mut m.index {
                map(index);
            }
        }
    }
}

fn machine_env(reginfo: &RegInfo) -> MachineEnv {
    let set = |regs: &[PReg]| -> PRegSet {
        let mut s = PRegSet::empty();
        for &p in regs {
            s.add(RaPReg::new(p.hw as usize, ra_class(p.class)));
        }
        s
    };
    MachineEnv {
        preferred_regs_by_class: [set(&reginfo.preferred[0]), set(&reginfo.preferred[1]), set(&reginfo.preferred[2])],
        non_preferred_regs_by_class: [set(&reginfo.non_preferred[0]), set(&reginfo.non_preferred[1]), set(&reginfo.non_preferred[2])],
        scratch_by_class: reginfo.scratch.map(|p| p.map(|p| RaPReg::new(p.hw as usize, ra_class(p.class)))),
        fixed_stack_slots: Vec::new(),
    }
}

fn ra_class(c: RegClass) -> RaRegClass {
    match c {
        RegClass::Gpr => RaRegClass::Int,
        // Scalar floats ride regalloc2's Float class (index 1, matching
        // the MachineEnv's per-class arrays).
        RegClass::Vec => RaRegClass::Float,
        RegClass::Vmx => RaRegClass::Vector,
    }
}

struct Adapter<'a> {
    f: &'a MFunction,
    ops: &'static OpcodeTable,
    ret_preg: PReg,
    vec_ret_preg: PReg,
    vmx_ret_preg: PReg,
    /// regalloc2 instruction id → (block, index within block).
    inst_loc: Vec<(BlockId, usize)>,
    block_start: Vec<usize>,
    /// Per-ra-inst regalloc2 operands, flattened.
    operands: Vec<RaOperand>,
    op_offsets: Vec<u32>,
    /// Per-ra-inst per-successor branch args, empty for non-branches.
    branch_args: Vec<Vec<SmallVec<[RaVReg; 4]>>>,
    clobbers: Vec<PRegSet>,
    succs: Vec<Vec<regalloc2::Block>>,
    preds: Vec<Vec<regalloc2::Block>>,
    block_params: Vec<Vec<RaVReg>>,
    /// Value-location labels: every rematerializable vreg over the whole
    /// function, so the allocator reports which vreg a spill slot holds
    /// at each program point (see `reload_vreg_at`).
    debug_labels: Vec<(RaVReg, RaInst, RaInst, u32)>,
}

impl<'a> Adapter<'a> {
    /// Register class the selection assigned to `v` (floats live in
    /// the Vec class; everything else is Gpr).
    fn vclass(&self, v: VReg) -> RaRegClass {
        ra_class(self.f.vreg_class[v.0 as usize])
    }

    fn new(f: &'a MFunction, isa: &'static dyn TargetIsa, remats: &std::collections::HashMap<VReg, MInst>) -> Self {
        let ops = isa.opcodes();
        let mut a = Adapter {
            f,
            ops,
            ret_preg: isa.abi().ret_reg(),
            vec_ret_preg: isa.abi().vec_ret_reg(),
            vmx_ret_preg: isa.abi().vmx_ret_reg(),
            inst_loc: Vec::new(),
            block_start: Vec::new(),
            operands: Vec::new(),
            op_offsets: Vec::new(),
            branch_args: Vec::new(),
            clobbers: Vec::new(),
            succs: f
                .blocks
                .iter()
                .map(|b| b.succs.iter().chain(&b.unwind_succs).map(|s| regalloc2::Block::new(*s as usize)).collect())
                .collect(),
            preds: vec![Vec::new(); f.blocks.len()],
            block_params: Vec::new(),
            debug_labels: Vec::new(),
        };
        a.block_params = f
            .blocks
            .iter()
            .map(|b| b.params.iter().map(|v| RaVReg::new(v.0 as usize, a.vclass(*v))).collect())
            .collect();
        for (bi, block) in f.blocks.iter().enumerate() {
            for &s in block.succs.iter().chain(&block.unwind_succs) {
                a.preds[s as usize].push(regalloc2::Block::new(bi));
            }
        }
        for (bi, block) in f.blocks.iter().enumerate() {
            a.block_start.push(a.inst_loc.len());
            for (ii, inst) in block.insts.iter().enumerate() {
                a.inst_loc.push((bi as BlockId, ii));
                let start = a.operands.len() as u32;
                a.collect_operands(inst);
                a.op_offsets.push(start);
                let mut clob = PRegSet::empty();
                let spec = ops.spec(inst.op);
                if spec.flags.call {
                    // A call result pinned in a register (FixedReg def)
                    // is written by the call: that preg must not also
                    // be a clobber (regalloc2 forbids the collision).
                    let mut reserved: Vec<PReg> = Vec::new();
                    let mut past_target = false;
                    for op in &inst.ops {
                        match op {
                            // The target (direct symbol or indirect
                            // register) separates result defs from
                            // argument uses.
                            Operand::Sym(_) | Operand::Reg(_) => past_target = true,
                            Operand::FixedReg(_, preg) if !past_target => reserved.push(*preg),
                            _ => {}
                        }
                    }
                    for &p in spec.flags.clobbers {
                        if reserved.contains(&p) {
                            continue;
                        }
                        clob.add(RaPReg::new(p.hw as usize, ra_class(p.class)));
                    }
                }
                if inst.op == OpId::ASM {
                    // The template destroys its declared clobbers and
                    // any register it mentions literally.
                    let blob = inst.asm.as_ref().expect("ASM inst without a blob");
                    for &p in &blob.clobbers {
                        clob.add(RaPReg::new(p.hw as usize, ra_class(p.class)));
                    }
                }
                a.clobbers.push(clob);
                let mut args: Vec<SmallVec<[RaVReg; 4]>> = inst
                    .branch
                    .as_ref()
                    .map(|br| br.args.iter().map(|edge| edge.iter().map(|v| RaVReg::new(v.0 as usize, a.vclass(*v))).collect()).collect())
                    .unwrap_or_default();
                // Unwind edges carry no block arguments: the unwinder
                // supplies the landing pad's payload values.
                if ii + 1 == block.insts.len() {
                    for _ in &block.unwind_succs {
                        args.push(SmallVec::new());
                    }
                }
                a.branch_args.push(args);
            }
        }

        if std::env::var_os("GLCC_RA_DEBUG2").is_some() {
            for (ri, chunk) in a.op_offsets.iter().enumerate() {
                let end = a.op_offsets.get(ri + 1).copied().unwrap_or(a.operands.len() as u32) as usize;
                let (bi, ii) = a.inst_loc[ri];
                eprintln!("RA2: {} inst {ri} (b{bi}.{ii}) op {:?}", f.name, f.blocks[bi as usize].insts[ii].op);
                for op in &a.operands[*chunk as usize..end] {
                    eprintln!("      {:?} v{} c{:?}", op.kind(), op.vreg().vreg(), op.constraint());
                }
            }
        }
        if std::env::var_os("GLCC_RA_DEBUG").is_some() {
            eprintln!("RA DEBUG: vreg_class = {:?}", f.vreg_class);
            let mut refs = vec![0usize; f.num_vregs as usize];
            for op in a.operands.iter() {
                refs[op.vreg().vreg()] += 1;
            }
            for b in &f.blocks {
                for v in &b.params {
                    refs[v.0 as usize] += 1;
                }
            }
            for br in &a.branch_args {
                for edge in br {
                    for v in edge {
                        refs[v.vreg()] += 1;
                    }
                }
            }
            for (v, n) in refs.iter().enumerate() {
                if *n == 0 {
                    eprintln!("RA DEBUG: vreg {v} referenced {n} times");
                }
            }
        }
        // Label the rematerializable values for the whole function: the
        // allocator then reports which one lives in each spill slot at
        // each program point, which is what a reload edit needs to know.
        // Block parameters are labeled too: a parameter coalesced with
        // a branch argument shares the argument's allocation range, so
        // without its own label a reload of the parameter looks like a
        // reload of the (rematerializable) argument from the one edge
        // that supplies it, and gets rematerialized with that edge's
        // value on every edge. Two labels on the range make the reload
        // ambiguous, which falls back to a plain reload.
        let num_insts = a.inst_loc.len();
        let mut remat_vregs: Vec<VReg> = remats.keys().copied().collect();
        for block in &f.blocks {
            for &p in &block.params {
                if !remats.contains_key(&p) && !remat_vregs.contains(&p) {
                    remat_vregs.push(p);
                }
            }
        }
        remat_vregs.sort_by_key(|v| v.0);
        remat_vregs.dedup();
        a.debug_labels = remat_vregs
            .iter()
            .map(|v| (RaVReg::new(v.0 as usize, a.vclass(*v)), RaInst::new(0), RaInst::new(num_insts), v.0))
            .collect();
        a
    }

    /// Build the regalloc2 operand list of one machine instruction.
    /// Framework pseudos are handled here; target opcodes go through
    /// their slot table. Physical registers in register slots are
    /// invisible to the allocator (the value they carry is guaranteed
    /// by the ABI or the encoding, not by allocation); frame-index
    /// bases are resolved post-RA.
    fn collect_operands(&mut self, inst: &MInst) {
        match inst.op {
            OpId::MOVE => {
                let dst = match &inst.ops[0] {
                    Operand::Reg(Reg::V(v)) => Some(*v),
                    _ => None,
                };
                let (Some(dst), Operand::Reg(src)) = (dst, &inst.ops[1]) else {
                    // Physical destination (call argument setup): only
                    // the source use is tracked.
                    if let Operand::Reg(Reg::V(v)) = &inst.ops[1] {
                        self.operands.push(RaOperand::new(
                            RaVReg::new(v.0 as usize, self.vclass(*v)),
                            OperandConstraint::Any,
                            OperandKind::Use,
                            OperandPos::Early,
                        ));
                    }
                    return;
                };
                match src {
                    // Move from a physical register (entry parameter,
                    // call result): the move itself defines the value,
                    // so the destination is unconstrained.
                    Reg::P(_) => self.operands.push(RaOperand::new(
                        RaVReg::new(dst.0 as usize, self.vclass(dst)),
                        OperandConstraint::Any,
                        OperandKind::Def,
                        OperandPos::Early,
                    )),
                    Reg::V(src) => {
                        // A plain copy: dst unconstrained, src read as
                        // is. (A Reuse-tied def here would assert in
                        // regalloc2 when the copy feeds a fixed use.)
                        self.operands.push(RaOperand::new(
                            RaVReg::new(dst.0 as usize, self.vclass(dst)),
                            OperandConstraint::Any,
                            OperandKind::Def,
                            OperandPos::Early,
                        ));
                        self.operands.push(RaOperand::new(
                            RaVReg::new(src.0 as usize, self.vclass(*src)),
                            OperandConstraint::Any,
                            OperandKind::Use,
                            OperandPos::Early,
                        ));
                    }
                    // Allocator-emitted move out of a spill slot: the
                    // destination is unconstrained.
                    Reg::Spill(_) => self.operands.push(RaOperand::new(
                        RaVReg::new(dst.0 as usize, self.vclass(dst)),
                        OperandConstraint::Any,
                        OperandKind::Def,
                        OperandPos::Early,
                    )),
                    Reg::FI(_) => panic!("glcc native backend: MOVE from frame slot"),
                }
                return;
            }
            OpId::RET => {
                // One return value pinned to the ABI return register;
                // aggregate returns pin each piece register explicitly.
                for op in inst.ops.iter() {
                    match op {
                        Operand::Reg(Reg::V(v)) => {
                            let class = self.vclass(*v);
                            // Scalar floats use regalloc2's Float class,
                            // vector values its Vector class; each returns
                            // in the target's corresponding return register.
                            let ret = match class {
                                RaRegClass::Float => self.vec_ret_preg,
                                RaRegClass::Vector => self.vmx_ret_preg,
                                _ => self.ret_preg,
                            };
                            self.operands.push(RaOperand::new(
                                RaVReg::new(v.0 as usize, class),
                                OperandConstraint::FixedReg(RaPReg::new(ret.hw as usize, class)),
                                OperandKind::Use,
                                OperandPos::Late,
                            ));
                        }
                        Operand::FixedReg(Reg::V(v), preg) => {
                            self.operands.push(RaOperand::new(
                                RaVReg::new(v.0 as usize, ra_class(preg.class)),
                                OperandConstraint::FixedReg(RaPReg::new(preg.hw as usize, ra_class(preg.class))),
                                OperandKind::Use,
                                OperandPos::Late,
                            ));
                        }
                        other => panic!("glcc native backend: ret operand {other:?}"),
                    }
                }
                return;
            }
            OpId::ASM => {
                // One RA operand per ops entry, kinds from the slot
                // table: uses land early, outputs late (so they may
                // reuse a dying input's register) unless the template
                // writes them before the inputs are consumed (`&`).
                // A read-modify-write slot pairs an early use (the
                // value read before the template) with a late def of
                // the output vreg; an unpinned def ties to the use
                // with `Reuse` so the template sees one register, the
                // way two-address opcodes do.
                let blob = inst.asm.as_ref().expect("ASM inst without a blob");
                // Operand indices are needed to tie a pinned output to
                // a pinned input. regalloc2 allows only one fixed def
                // and fixed use of a register at an instruction when
                // they are tied; separate constraints conflict (and
                // any `Reuse` operand forces the other inputs to the
                // late point, where they meet the fixed def).
                let mut slot_base = Vec::with_capacity(blob.slots.len());
                let mut total = 0usize;
                for slot in &blob.slots {
                    slot_base.push(total);
                    total += blob.ops_of(slot);
                }
                let pinned_inputs: Vec<(PReg, usize)> = blob
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, slot)| slot.is_use && !slot.is_def && !slot.early)
                    .filter_map(|(i, slot)| slot.pin.map(|preg| (preg, slot_base[i])))
                    .collect();
                // CPUIID is the one early-boot template with matching
                // inputs on multiple pinned outputs (`"0"`/`"2"`); keep
                // the general Reuse path for everything else until
                // regalloc2 can encode that shape directly.
                let cpuid = blob.template.contains("cpuid");
                let tied_targets: Vec<bool> = {
                    let mut v = vec![false; blob.slots.len()];
                    for slot in &blob.slots {
                        if let Some(target) = slot.rides {
                            v[target] = true;
                        }
                    }
                    v
                };
                let mut next = 0usize;
                let mut ra_index = 0usize;
                for (slot_index, slot) in blob.slots.iter().enumerate() {
                    let count = blob.ops_of(slot);
                    for k in 0..count {
                        let (v, pin) = match &inst.ops[next + k] {
                            Operand::Reg(Reg::V(v)) => (*v, None),
                            Operand::FixedReg(Reg::V(v), preg) => (*v, Some(*preg)),
                            other => panic!("glcc native backend: asm operand {other:?}"),
                        };
                        // The def side of a read-modify-write pair reuses
                        // the pair's use operand (pushed just before it).
                        // A plain pinned output ties to a pinned input of
                        // the same register when there is one, giving the
                        // allocator a single fixed range.
                        let constraint = if slot.is_use && slot.is_def && k == 1 {
                            // A matching input gives regalloc2 a fixed use
                            // and a def in the same register; pinning the
                            // def too is the only way it keeps them
                            // together. Plain `+` inouts reuse the use.
                            match pin {
                                Some(preg) if cpuid && tied_targets[slot_index] => OperandConstraint::FixedReg(RaPReg::new(preg.hw as usize, ra_class(preg.class))),
                                Some(_) | None => OperandConstraint::Reuse(ra_index - 1),
                            }
                        } else if let Some(preg) = pin {
                            let tied = (!slot.early && slot.is_def && !slot.is_use)
                                .then(|| pinned_inputs.iter().find(|(p, _)| *p == preg).map(|(_, index)| *index))
                                .flatten();
                            match tied {
                                Some(index) => OperandConstraint::Reuse(index),
                                None => OperandConstraint::FixedReg(RaPReg::new(preg.hw as usize, ra_class(preg.class))),
                            }
                        } else {
                            OperandConstraint::Any
                        };
                        let is_def = slot.is_def && (!slot.is_use || k == 1);
                        // A tied read-write pair is expressed by `Reuse`
                        // on a late def, which regalloc2 requires; the
                        // reuse also forces the other inputs late, so
                        // `&` isolation is preserved without an early
                        // def, which the allocator cannot express with
                        // a matching constraint.
                        let (kind, pos) = match (is_def, slot.early && !(slot.is_use && slot.is_def)) {
                            (true, true) => (OperandKind::Def, OperandPos::Early),
                            (true, false) => (OperandKind::Def, OperandPos::Late),
                            (false, _) => (OperandKind::Use, OperandPos::Early),
                        };
                        self.operands.push(RaOperand::new(RaVReg::new(v.0 as usize, self.vclass(v)), constraint, kind, pos));
                        ra_index += 1;
                    }
                    next += count;
                }
                return;
            }
            OpId::SPILL | OpId::RELOAD | OpId::JMP | OpId::UNREACHABLE | OpId::NOP => return,
            _ => {}
        }

        let spec = self.ops.spec(inst.op);
        if spec.flags.call {
            // Calls take their arguments/results as dynamically-many
            // pinned operands: FixedReg uses in ABI order, plus the
            // result def in the return register.
            // FixedReg operands before the target are defs (the call
            // result in the return register), the rest are uses.
            let mut past_target = false;
            for op in &inst.ops {
                match op {
                    Operand::Sym(_) => past_target = true,
                    Operand::FixedReg(Reg::V(v), preg) => {
                        let (kind, pos) = if past_target {
                            (OperandKind::Use, OperandPos::Early)
                        } else {
                            (OperandKind::Def, OperandPos::Late)
                        };
                        self.operands.push(RaOperand::new(
                            RaVReg::new(v.0 as usize, ra_class(preg.class)),
                            OperandConstraint::FixedReg(RaPReg::new(preg.hw as usize, ra_class(preg.class))),
                            kind,
                            pos,
                        ));
                    }
                    // The indirect callee is an ordinary register use.
                    Operand::Reg(Reg::V(v)) => {
                        past_target = true;
                        self.operands.push(RaOperand::new(
                            RaVReg::new(v.0 as usize, self.vclass(*v)),
                            OperandConstraint::Reg,
                            OperandKind::Use,
                            OperandPos::Early,
                        ));
                    }
                    // The indirect callee rides the dedicated pin
                    // register as a physical operand; like Sym, it is
                    // the def/use divide for the remaining pins.
                    Operand::Reg(Reg::P(_)) => past_target = true,
                    Operand::Imm(_) => {}
                    other => panic!("glcc native backend: call operand {other:?}"),
                }
            }
            return;
        }
        // Table constraints index slots, but regalloc2 indexes the
        // instruction's operand list, which omits memory and immediate
        // slots. Resolve each reusing def through the operand index its
        // source slot actually got.
        let operand_base = self.operands.len();
        let mut slot_operand: Vec<Option<usize>> = Vec::with_capacity(spec.slots.len());
        let mut next_operand = operand_base;
        for (slot, op) in spec.slots.iter().zip(&inst.ops) {
            if matches!((slot.kind, op), (SlotKind::Reg(_), Operand::Reg(Reg::V(_)))) {
                slot_operand.push(Some(next_operand));
                next_operand += 1;
            } else {
                slot_operand.push(None);
            }
        }
        for (slot, op) in spec.slots.iter().zip(&inst.ops) {
            match (slot.kind, op) {
                (SlotKind::Reg(_), Operand::Reg(Reg::V(v))) => {
                    let constraint = match slot.constraint {
                        Constraint::Any => OperandConstraint::Any,
                        Constraint::Reg => OperandConstraint::Reg,
                        Constraint::Fixed(p) => OperandConstraint::FixedReg(RaPReg::new(p.hw as usize, ra_class(p.class))),
                        Constraint::Reuse(n) => match slot_operand.get(n as usize).copied().flatten() {
                            Some(index) => OperandConstraint::Reuse(index - operand_base),
                            None => OperandConstraint::Any,
                        },
                        Constraint::ImmRange(..) => unreachable!("imm range on register slot"),
                    };
                    // Reuse defs land late (regalloc2 requires it);
                    // other defs land late so they may reuse an early
                    // use's register.
                    let (kind, pos) = if slot.def {
                        (OperandKind::Def, OperandPos::Late)
                    } else {
                        (OperandKind::Use, OperandPos::Early)
                    };
                    self.operands.push(RaOperand::new(RaVReg::new(v.0 as usize, self.vclass(*v)), constraint, kind, pos));
                }
                (SlotKind::Reg(_), Operand::Reg(_)) => {}
                // Reg-or-memory x86 operand forms: the memory side
                // contributes no operand of its own (its bases are
                // collected below).
                (SlotKind::Reg(_), Operand::Mem(_)) => {}
                (SlotKind::Imm, Operand::Imm(_)) | (SlotKind::FrameIndex, Operand::FrameIndex(_)) | (SlotKind::Sym, Operand::Sym(_)) => {}
                (SlotKind::Mem, Operand::Mem(_)) => {}
                _ => panic!("glcc native backend: opcode {} slot {slot:?} got {op:?}", spec.name),
            }
        }
        // Memory operands' base/index registers are ordinary uses.
        for op in &inst.ops {
            if let Operand::Mem(m) = op {
                for r in [m.base, m.index] {
                    if let Some(Reg::V(v)) = r {
                        self.operands.push(RaOperand::new(
                            RaVReg::new(v.0 as usize, self.vclass(v)),
                            OperandConstraint::Reg,
                            OperandKind::Use,
                            OperandPos::Early,
                        ));
                    }
                }
            }
        }
    }
}

impl<'a> RaFunctionTrait for Adapter<'a> {
    fn num_insts(&self) -> usize {
        self.inst_loc.len()
    }

    fn num_blocks(&self) -> usize {
        self.f.blocks.len()
    }

    fn entry_block(&self) -> regalloc2::Block {
        regalloc2::Block::new(0)
    }

    fn block_insns(&self, block: regalloc2::Block) -> InstRange {
        let b = block.index();
        let start = self.block_start[b];
        let end = if b + 1 < self.block_start.len() { self.block_start[b + 1] } else { self.inst_loc.len() };
        InstRange::new(RaInst::new(start), RaInst::new(end))
    }

    fn block_succs(&self, block: regalloc2::Block) -> &[regalloc2::Block] {
        &self.succs[block.index()]
    }

    fn block_preds(&self, block: regalloc2::Block) -> &[regalloc2::Block] {
        &self.preds[block.index()]
    }

    fn block_params(&self, block: regalloc2::Block) -> &[RaVReg] {
        &self.block_params[block.index()]
    }

    fn is_ret(&self, insn: RaInst) -> bool {
        let op = self.mir_inst(insn).op;
        op == OpId::RET || op == OpId::UNREACHABLE
    }

    fn is_branch(&self, insn: RaInst) -> bool {
        self.mir_inst(insn).branch.is_some()
    }

    fn branch_blockparams(&self, _block: regalloc2::Block, insn: RaInst, succ_idx: usize) -> &[RaVReg] {
        &self.branch_args[insn.index()][succ_idx]
    }

    fn inst_operands(&self, insn: RaInst) -> &[RaOperand] {
        let start = self.op_offsets[insn.index()] as usize;
        let end = if insn.index() + 1 < self.op_offsets.len() {
            self.op_offsets[insn.index() + 1] as usize
        } else {
            self.operands.len()
        };
        &self.operands[start..end]
    }

    fn inst_clobbers(&self, insn: RaInst) -> PRegSet {
        self.clobbers[insn.index()]
    }

    fn num_vregs(&self) -> usize {
        self.f.num_vregs as usize
    }

    fn debug_value_labels(&self) -> &[(RaVReg, RaInst, RaInst, u32)] {
        &self.debug_labels
    }

    fn spillslot_size(&self, class: RaRegClass) -> usize {
        match class {
            RaRegClass::Float | RaRegClass::Vector => 2,
            _ => 1,
        }
    }
}

impl<'a> Adapter<'a> {
    fn mir_inst(&self, insn: RaInst) -> &MInst {
        let (bi, ii) = self.inst_loc[insn.index()];
        &self.f.blocks[bi as usize].insts[ii]
    }
}

static VERBOSE_LOGGER: VerboseLogger = VerboseLogger;
struct VerboseLogger;
impl log::Log for VerboseLogger {
    fn enabled(&self, meta: &log::Metadata) -> bool {
        meta.level() <= log::Level::Trace
    }
    fn log(&self, record: &log::Record) {
        eprintln!("RA: {}", record.args());
    }
    fn flush(&self) {}
}

#[cfg(test)]
mod parallel_move_tests {
    use super::*;
    use crate::machine::{PReg, Reg, RegClass};

    fn preg(hw: u8) -> Reg {
        Reg::P(PReg { hw, class: RegClass::Gpr })
    }

    /// Apply the emitted moves in order to a register file and check
    /// that every destination ends up with its original source value.
    fn check(pending: &[(Reg, Reg)], scratch_hw: u8) {
        let mut emitted = pending.to_vec();
        let moves = resolve_parallel(&mut emitted, |_| PReg {
            hw: scratch_hw,
            class: RegClass::Gpr,
        });
        let mut state: Vec<Option<u8>> = vec![None; 16];
        for (i, slot) in state.iter_mut().enumerate() {
            *slot = Some(i as u8);
        }
        let value = |state: &Vec<Option<u8>>, r: Reg| match r {
            Reg::P(p) => state[p.hw as usize],
            _ => None,
        };
        // Snapshot the sources before any move executes.
        let expected: Vec<(u8, Option<u8>)> = pending
            .iter()
            .filter_map(|(d, s)| match d {
                Reg::P(p) => Some((p.hw, value(&state, *s))),
                _ => None,
            })
            .collect();
        for (d, s) in &moves {
            let Reg::P(dp) = *d else { continue };
            let v = value(&state, *s);
            state[dp.hw as usize] = v;
        }
        for (dst, want) in expected {
            assert_eq!(state[dst as usize], want, "move set {pending:?} emitted {moves:?}");
        }
    }

    #[test]
    fn resolves_permutations_and_cycles() {
        // Every permutation of 4 destinations with a few duplicated
        // sources, plus cycles, over a scratch-free register pool.
        let regs = [0u8, 1, 2, 3, 4, 5];
        fn permute(pending: &mut Vec<(Reg, Reg)>, dsts: &[u8], srcs: &[u8], k: usize) {
            if k == dsts.len() {
                if !pending.is_empty() {
                    check(pending, 6);
                }
                return;
            }
            for &s in srcs {
                if s == dsts[k] {
                    continue;
                }
                pending.push((preg(dsts[k]), preg(s)));
                permute(pending, dsts, srcs, k + 1);
                pending.pop();
            }
        }
        permute(&mut Vec::new(), &[0, 1, 2], &regs, 0);
        permute(&mut Vec::new(), &[0, 1, 2, 3], &[0, 1, 2, 3], 0);
    }

    #[test]
    fn entry_pins_preserve_self_move_source() {
        use crate::machine::{MInst, Operand, Width};
        let mov = |dst: u8, src: u8| MInst::new(OpId::MOVE, Width::W64, smallvec::smallvec![Operand::Reg(preg(dst)), Operand::Reg(preg(src))]);
        // x86 hw: rdx=2, rsi=6, rdi=7. A dead first parameter pinned
        // into rsi, the live second parameter already home in rsi
        // (self-move), and the third in rdi: the dead pin must not
        // clobber the live rsi value.
        let mut plan = vec![mov(6, 7), mov(6, 6), mov(7, 2)];
        resolve_entry_pins(&mut plan, &crate::x64::X64_ISA, &[false, true, true]);
        let mut state = [0u8; 16];
        state[7] = 10; // rdi: dead first parameter
        state[6] = 20; // rsi: live second parameter
        state[2] = 30; // rdx: third parameter
        for inst in &plan {
            let (Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(s))) = (&inst.ops[0], &inst.ops[1]) else {
                continue;
            };
            state[d.hw as usize] = state[s.hw as usize];
        }
        assert_eq!(state[6], 20, "live parameter in rsi clobbered: {plan:?}");
        assert_eq!(state[7], 30, "third parameter not pinned into rdi: {plan:?}");
    }

    #[test]
    fn entry_pins_dead_self_move_does_not_claim_register() {
        use crate::machine::{MInst, Operand, Width};
        let mov = |dst: u8, src: u8| MInst::new(OpId::MOVE, Width::W64, smallvec::smallvec![Operand::Reg(preg(dst)), Operand::Reg(preg(src))]);
        // The mirror image: the dead first parameter took the live
        // second parameter's home register as a self-move, and the
        // live pin moves rsi into rax. Dropping the live pin (the old
        // self-move-claims rule) returned the dead first parameter.
        let mut plan = vec![mov(0, 0), mov(0, 6)];
        resolve_entry_pins(&mut plan, &crate::x64::X64_ISA, &[false, true]);
        let mut state = [0u8; 16];
        state[0] = 10; // rax: dead first parameter
        state[6] = 20; // rsi: live second parameter
        for inst in &plan {
            let (Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(s))) = (&inst.ops[0], &inst.ops[1]) else {
                continue;
            };
            state[d.hw as usize] = state[s.hw as usize];
        }
        assert_eq!(state[0], 20, "live parameter not pinned into rax: {plan:?}");
    }

    #[test]
    fn resolves_random_duplicate_source_sets() {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..5000 {
            let n = 1 + (next() % 5) as usize;
            let mut dsts: Vec<u8> = Vec::new();
            while dsts.len() < n {
                let d = (next() % 6) as u8;
                if !dsts.contains(&d) {
                    dsts.push(d);
                }
            }
            let pending: Vec<(Reg, Reg)> = dsts.iter().map(|&d| (preg(d), preg((next() % 6) as u8))).collect();
            check(&pending, 6);
        }
    }
}
