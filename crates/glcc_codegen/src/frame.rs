//! Frame layout and ABI frame expansion, run post-allocation when the
//! frame size and callee-saved set are known. The register allocator
//! never sees these instructions: they are emitted with physical
//! registers and fixed stack-pointer adjustments only.

use crate::isa::TargetIsa;
use crate::machine::{MFunction, Reg};

/// Assign offsets to frame slots (user slots, then the allocator's
/// spill slots, which `ra.rs` already appended) and fix the total frame
/// size. A slot's `offset` is its top edge below the frame pointer: it
/// spans `[rbp - offset, rbp - offset + size)`, so successive slots
/// stack downward and never overlap. The target's encoder turns
/// offsets into `-offset` displacements.
pub fn layout(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    // Slots start below the callee-saved registers the prologue pushes
    // directly under the frame pointer.
    f.frame.saved_callee_bytes = isa.save_area_bytes(f, f.frame.saved_callee);
    let mut cursor: u32 = 8 + f.frame.saved_callee_bytes + isa.extra_frame_bytes();
    for slot in &mut f.frame.slots {
        let base = align_up(cursor, slot.align.max(1));
        slot.offset = base + slot.size;
        cursor = base + slot.size;
    }
    if std::env::var_os("GLCC_FRAME_DEBUG").is_some() {
        eprintln!("FRAME {} size={} outgoing={} cursor={}", f.name, align_up(cursor + f.frame.outgoing_args.max(isa.abi().shadow_space().max(0) as u32), 16), f.frame.outgoing_args, cursor);
        for (i, slot) in f.frame.slots.iter().enumerate() {
            eprintln!("  slot{} size={} align={} offset={}", i, slot.size, slot.align, slot.offset);
        }
    }
    // Win64's shadow store is required at every call site, so the frame
    // always reserves at least that much outgoing space.
    let outgoing = f.frame.outgoing_args.max(isa.abi().shadow_space().max(0) as u32);
    f.frame.frame_size = align_up(cursor + outgoing, 16);
}

/// Frame-index bases become frame-pointer-relative memory operands
/// (address = rbp - offset + disp).
fn resolve_frame_refs(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    let fp = isa.reginfo().frame_ptr;
    let slots = &f.frame.slots;
    for block in &mut f.blocks {
        for inst in &mut block.insts {
            for op in inst.ops.iter_mut() {
                if let crate::machine::Operand::Mem(m) = op
                    && let Some(Reg::FI(slot)) = m.base
                {
                    m.base = Some(Reg::P(fp));
                    m.disp -= slots[slot as usize].offset as i64;
                }
            }
        }
    }
}

/// Insert the target's prologue and epilogues, or leave a leaf function
/// with nothing to save and nowhere to spill untouched.
pub fn expand(f: &mut MFunction, isa: &'static dyn TargetIsa) {
    let saved_callee = used_callee_saved(f, isa);
    if saved_callee == 0 && frameless(f, isa) {
        f.frame.frameless = true;
        f.frame.frame_size = 0;
        f.frame.prologue_len = 0;
        f.frame.stack_adjust = 0;
        return;
    }
    f.frame.saved_callee = saved_callee;
    f.frame.no_frame_pointer = no_frame_pointer(f, isa);
    layout(f, isa);
    resolve_frame_refs(f, isa);
    isa.abi().emit_prologue(f);
    isa.abi().insert_epilogues(f);
}

/// Whether a function needs no frame at all: no slots, no outgoing area,
/// no callee-saved registers (checked by the caller), no calls whose
/// stack must be aligned or shadowed, and no reference to the frame
/// pointer (stack-passed parameters, a variadic definition's register
/// save). Inline asm and unwinding are excluded because both describe
/// the frame in terms the backend cannot rewrite.
fn frameless(f: &MFunction, isa: &'static dyn TargetIsa) -> bool {
    if !f.frame.slots.is_empty() || f.frame.outgoing_args != 0 || f.personality.is_some() || !isa.abi().frameless_leaf() {
        return false;
    }
    let frame_ptr = isa.reginfo().frame_ptr;
    let touches = |r: &Reg| *r == Reg::P(frame_ptr);
    for block in &f.blocks {
        for inst in &block.insts {
            if inst.asm.is_some() || isa.opcodes().spec(inst.op).flags.call || inst.eh_unwind.is_some() {
                return false;
            }
            for op in &inst.ops {
                match op {
                    crate::machine::Operand::Reg(r) | crate::machine::Operand::FixedReg(r, _) => {
                        if touches(r) {
                            return false;
                        }
                    }
                    crate::machine::Operand::Mem(m) if (m.base.as_ref().is_some_and(touches) || m.index.as_ref().is_some_and(touches)) => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

/// Whether the prologue can skip the frame pointer entirely: it
/// pushes the callee-saved registers and subtracts at most an
/// alignment pad, so nothing may address the frame through the
/// frame pointer (slots, stack-passed arguments, the variadic
/// register save area, and debug homes all do), and no landing-pad
/// or inline-asm body may describe the frame some other way. The
/// Win64 shadow store counts as an outgoing area, which keeps
/// Win64 callers on the frame-pointer path (their stack arguments
/// live at fixed rsp offsets the epilogue teardown would move).
fn no_frame_pointer(f: &MFunction, isa: &'static dyn TargetIsa) -> bool {
    if isa.name() != "x86_64"
        || !f.frame.slots.is_empty()
        || !f.value_slots.is_empty()
        || f.frame.outgoing_args != 0
        || f.personality.is_some()
    {
        return false;
    }
    let frame_ptr = isa.reginfo().frame_ptr;
    let touches = |r: &Reg| *r == Reg::P(frame_ptr);
    for block in &f.blocks {
        for inst in &block.insts {
            if inst.asm.is_some() || inst.eh_unwind.is_some() {
                return false;
            }
            for op in &inst.ops {
                match op {
                    crate::machine::Operand::Reg(r) | crate::machine::Operand::FixedReg(r, _) => {
                        if touches(r) {
                            return false;
                        }
                    }
                    crate::machine::Operand::Mem(m) if (m.base.as_ref().is_some_and(touches) || m.index.as_ref().is_some_and(touches)) => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

fn align_up(v: u32, align: u32) -> u32 {
    v.div_ceil(align) * align
}

/// How many callee-saved registers this (post-RA) function references:
/// the prologue pushes exactly those under the frame pointer, and the
/// slot layout must start below them.
pub fn used_callee_saved(f: &MFunction, isa: &'static dyn TargetIsa) -> u32 {
    let reginfo = isa.reginfo();
    let mut used = std::collections::HashSet::<(u8, u8)>::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(blob) = &inst.asm {
                for &p in &blob.clobbers {
                    if reginfo.info(p).callee_saved {
                        used.insert((p.hw, p.class as u8));
                    }
                }
            }
            for op in &inst.ops {
                match op {
                    crate::machine::Operand::Reg(Reg::P(p)) | crate::machine::Operand::FixedReg(Reg::P(p), _) => {
                        if reginfo.info(*p).callee_saved {
                            used.insert((p.hw, p.class as u8));
                        }
                    }
                    crate::machine::Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::P(p)) = r
                                && reginfo.info(p).callee_saved
                            {
                                used.insert((p.hw, p.class as u8));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    used.len() as u32
}
