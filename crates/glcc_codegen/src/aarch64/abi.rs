//! AAPCS64 calling convention: scalars in x0-x7 / v0-v7, homogeneous
//! float aggregates in V registers at member width, other small
//! composites as 8-byte chunks in X registers, larger composites by
//! reference (the caller copies; the pointer rides an X register), and
//! memory-class returns through the indirect-result register x8 (which
//! is not part of the x0-x7 argument pool).

use glcc_mir::Ty;

use crate::isa::{AbiImpl, ParamLoc, RetLoc};
use crate::machine::{MFunction, MInst, Operand, PReg, Reg};

use super::regs;
use super::tables::{Op, op_id};

pub struct Aapcs64;

impl AbiImpl for Aapcs64 {
    fn ret_loc(&self, ty: &Ty) -> RetLoc {
        match ty {
            Ty::Void => RetLoc::Void,
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => RetLoc::Reg(PReg::gpr(0)),
            // A 128-bit integer returns in the x0:x1 pair.
            Ty::Int { bits } if *bits <= 128 => RetLoc::Regs([PReg::gpr(0), PReg::gpr(1), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0)], 2),
            Ty::WideInt { .. } if ty.size_bytes() <= 16 => RetLoc::Regs([PReg::gpr(0), PReg::gpr(1), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0), PReg::gpr(0)], 2),
            Ty::WideInt { .. } => RetLoc::Memory,
            Ty::Bool => RetLoc::Reg(PReg::gpr(0)),
            // F128 returns in v0 per AAPCS64.
            Ty::Float(_) => RetLoc::Reg(PReg::vec(0)),
            Ty::Struct { .. } if hfa_pieces(ty).is_some() => {
                let pieces = hfa_pieces(ty).expect("checked above");
                let mut pregs = [PReg::vec(0); 8];
                for (i, _) in pieces.iter().enumerate() {
                    pregs[i] = PReg::vec(i as u8);
                }
                RetLoc::Regs(pregs, pieces.len() as u8)
            }
            Ty::Struct { .. } if ty.size_bytes() <= 16 => {
                let n = ty.size_bytes().div_ceil(8) as usize;
                let mut pregs = [PReg::gpr(0); 8];
                for (i, preg) in pregs.iter_mut().enumerate().take(n) {
                    *preg = PReg::gpr(i as u8);
                }
                RetLoc::Regs(pregs, n as u8)
            }
            Ty::Struct { .. } => RetLoc::Memory,
            _ => panic!("glcc native backend: return type {ty:?} not yet supported"),
        }
    }

    fn param_loc(&self, gp_used: usize, fp_used: usize, ty: &Ty) -> ParamLoc {
        match ty {
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // A 128-bit integer crosses in an even GP register pair
            // (AAPCS64 16-byte alignment), like a 16-byte composite.
            Ty::Int { bits } if *bits <= 128 => {
                let start = gp_used.next_multiple_of(2);
                if start + 2 > regs::ARG_REGS.len() {
                    ParamLoc::Stack
                } else {
                    let mut pregs = [regs::ARG_REGS[0]; 8];
                    pregs[..2].copy_from_slice(&regs::ARG_REGS[start..start + 2]);
                    ParamLoc::Regs(pregs, 2)
                }
            }
            Ty::WideInt { .. } if ty.size_bytes() <= 16 => {
                let chunks = ty.size_bytes().div_ceil(8) as usize;
                let start = if chunks > 1 { gp_used.next_multiple_of(2) } else { gp_used };
                if start + chunks > regs::ARG_REGS.len() {
                    ParamLoc::Stack
                } else {
                    let mut pregs = [regs::ARG_REGS[0]; 8];
                    pregs[..chunks].copy_from_slice(&regs::ARG_REGS[start..(chunks + start)]);
                    ParamLoc::Regs(pregs, chunks as u8)
                }
            }
            // Wider wide integers cross by reference like large
            // composites: one GP slot holds the caller's copy pointer.
            Ty::WideInt { .. } => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::Bool => self.param_loc(gp_used, fp_used, &Ty::Int { bits: 8 }),
            Ty::Float(_) => {
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // va_list decays to a pointer to the caller's tag; array
            // parameters decay to a pointer to the first element.
            Ty::BuiltinVaList { .. } | Ty::Array { .. } => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // HFAs cross in V registers at member count, whatever
            // their total size (four quads are 64 bytes in q0-q3).
            Ty::Struct { .. } if hfa_pieces(ty).is_some() => {
                let pieces = hfa_pieces(ty).expect("checked above");
                if fp_used + pieces.len() > regs::VEC_ARG_REGS.len() {
                    return ParamLoc::Stack;
                }
                let mut pregs = [regs::VEC_ARG_REGS[0]; 8];
                pregs[..pieces.len()].copy_from_slice(&regs::VEC_ARG_REGS[fp_used..(pieces.len() + fp_used)]);
                ParamLoc::Regs(pregs, pieces.len() as u8)
            }
            Ty::Struct { .. } if ty.size_bytes() <= 16 => {
                let chunks = ty.size_bytes().div_ceil(8) as usize;
                // A 16-byte-aligned composite takes an even register
                // pair (mirrored by va_gp_align16 on the callee side);
                // the skipped register is consumed, which the callers'
                // counters recover from the returned indices.
                let start = if glcc_mir::ty::ty_align(ty) == 16 && chunks > 1 {
                    gp_used.next_multiple_of(2)
                } else {
                    gp_used
                };
                if start + chunks > regs::ARG_REGS.len() {
                    return ParamLoc::Stack;
                }
                let mut pregs = [regs::ARG_REGS[0]; 8];
                pregs[..chunks].copy_from_slice(&regs::ARG_REGS[start..(chunks + start)]);
                ParamLoc::Regs(pregs, chunks as u8)
            }
            // Larger composites cross by reference: one GP slot holds
            // the pointer; the caller makes the copy (the call hook).
            Ty::Struct { .. } => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            _ => panic!("glcc native backend: parameter type {ty:?} not yet supported"),
        }
    }

    fn arg_regs(&self) -> &'static [PReg] {
        regs::ARG_REGS
    }

    fn vec_arg_regs(&self) -> &'static [PReg] {
        regs::VEC_ARG_REGS
    }

    fn ret_reg(&self) -> PReg {
        PReg::gpr(0)
    }

    fn vec_ret_reg(&self) -> PReg {
        PReg::vec(0)
    }

    fn caller_saved(&self) -> &'static [PReg] {
        regs::ALL_CALLER_SAVED
    }

    fn emit_prologue(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let entry = &mut f.blocks[0];
        let mut pre: Vec<MInst> = Vec::new();
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::X29);
        let lr = PReg::gpr(regs::X30);
        // Reserve the frame-pointer/link pair, store it, and aim x29
        // at it. Stack arguments live at x29+16 from here on.
        pre.push(sub_i(sp, sp, 16));
        pre.push(MInst::new(
            op_id(Op::StpI),
            crate::machine::Width::W64,
            vec![Operand::Reg(Reg::P(fp)), Operand::Reg(Reg::P(lr)), Operand::Mem(sp_mem(0))],
        ));
        pre.push(add_i(fp, sp, 0));
        // Body frame: frame_size counts from x29 down (the fp/link
        // pair sits at [x29], above it in the caller's space).
        // The frame grows downward: the adjustment is negative.
        sp_adjust(&mut pre, sp, sp, -(f.frame.frame_size as i64));
        // Callee-saved registers sit at [x29 - 8*(i+1)], inside the
        // space frame.rs reserved (slots start below x29-8-8n).
        for (i, preg) in saved.iter().enumerate() {
            let mem = crate::machine::MemOperand {
                base: Some(Reg::P(fp)),
                index: None,
                scale: 0,
                disp: -8 * (i as i64 + 1),
                sym: None,
            };
            let op = if preg.class == crate::machine::RegClass::Vec { Op::FStore } else { Op::Store };
            pre.push(MInst::new(op_id(op), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*preg)), Operand::Mem(mem)]));
        }
        entry.insts.splice(0..0, pre);
    }

    fn insert_epilogues(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::X29);
        for block in &mut f.blocks {
            for i in 0..block.insts.len() {
                if block.insts[i].op != crate::machine::OpId::RET {
                    continue;
                }
                let mut restore: Vec<MInst> = Vec::new();
                for (k, preg) in saved.iter().enumerate().rev() {
                    let mem = crate::machine::MemOperand {
                        base: Some(Reg::P(fp)),
                        index: None,
                        scale: 0,
                        disp: -8 * (k as i64 + 1),
                        sym: None,
                    };
                    let op = if preg.class == crate::machine::RegClass::Vec { Op::FLoad } else { Op::Load };
                    restore.push(MInst::new(op_id(op), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*preg)), Operand::Mem(mem)]));
                }
                // mov sp, x29; ldp x29, x30, [sp], #16 — the pair is
                // read from x29's slot while sp still points at it.
                restore.push(add_i(sp, fp, 0));
                restore.push(MInst::new(
                    op_id(Op::LdpPost),
                    crate::machine::Width::W64,
                    vec![Operand::Reg(Reg::P(fp)), Operand::Reg(Reg::P(PReg::gpr(regs::X30))), Operand::Mem(sp_mem(16))],
                ));
                block.insts.splice(i..i, restore);
                break;
            }
        }
    }
}

/// Stack adjustment below the frame pointer, split into the shifted
/// and low imm12 parts when the value exceeds one imm12.
pub(crate) fn sp_adjust(insts: &mut Vec<MInst>, d: PReg, a: PReg, imm: i64) {
    if imm == 0 {
        return;
    }
    // Decompose the magnitude into a 4096-multiple (encoded with the
    // imm12<<12 shift form) plus a low imm12 remainder.
    let (add, amount) = if imm > 0 { (true, imm) } else { (false, -imm) };
    let hi = (amount / 4096) * 4096;
    let lo = amount % 4096;
    let adj = |d2: PReg, base: PReg, v: i64| {
        if add { add_i(d2, base, v) } else { sub_i(d2, base, v) }
    };
    if hi != 0 {
        insts.push(adj(d, a, hi));
        if lo != 0 {
            insts.push(adj(d, d, lo));
        }
    } else {
        insts.push(adj(d, a, lo));
    }
}

fn sub_i(d: PReg, a: PReg, imm: i64) -> MInst {
    MInst::new(
        op_id(Op::SubI),
        crate::machine::Width::W64,
        vec![Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(a)), Operand::Imm(imm)],
    )
}

fn add_i(d: PReg, a: PReg, imm: i64) -> MInst {
    MInst::new(
        op_id(Op::AddI),
        crate::machine::Width::W64,
        vec![Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(a)), Operand::Imm(imm)],
    )
}

fn sp_mem(disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::P(PReg::gpr(regs::SP))),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

/// The callee-saved registers this (post-RA) function actually uses, in
/// save order. Mirrors the generic scan in `frame.rs` but returns the
/// registers themselves so the prologue can store them by name.
fn used_callee_saved(f: &MFunction) -> Vec<PReg> {
    let mut used = std::collections::HashSet::<(u8, u8)>::new();
    for b in &f.blocks {
        for inst in &b.insts {
            for op in &inst.ops {
                match op {
                    Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => {
                        if super::tables::REGINFO.info(*p).callee_saved {
                            used.insert((p.hw, p.class as u8));
                        }
                    }
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::P(p)) = r
                                && super::tables::REGINFO.info(p).callee_saved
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
    regs::CALLEE_SAVED.iter().copied().filter(|p| used.contains(&(p.hw, p.class as u8))).collect()
}

/// HFA member pieces (up to four same-width float members of width
/// 4, 8, or 16), or `None`. Returns the member byte widths. The
/// aggregate's alignment must be the natural member alignment:
/// over-aligned aggregates (e.g. `_Alignas(16)` doubles) are not
/// HFAs in AAPCS64, while quad members are — their natural alignment
/// is 16, so a `{long double}` struct is an HFA in a q register.
pub(crate) fn hfa_pieces(ty: &Ty) -> Option<Vec<u64>> {
    let mut leaves: Vec<(u64, u64, bool)> = Vec::new(); // (offset, size, float)
    leaves_of(ty, 0, &mut leaves);
    if leaves.is_empty() || leaves.len() > 4 {
        return None;
    }
    let width = leaves[0].1;
    if width != 4 && width != 8 && width != 16 {
        return None;
    }
    if glcc_mir::ty::ty_align(ty) != width {
        return None;
    }
    let mut off = 0u64;
    let mut pieces = Vec::new();
    for (leaf_off, len, float) in &leaves {
        if !float || *len != width || *leaf_off != off {
            return None;
        }
        pieces.push(*len);
        off += len;
    }
    Some(pieces)
}

/// Flatten a (possibly nested) aggregate into its leaf fields.
fn leaves_of(ty: &Ty, base: u64, out: &mut Vec<(u64, u64, bool)>) {
    match ty {
        Ty::Struct { fields, offsets, .. } => {
            for (f, off) in fields.iter().zip(offsets.iter()) {
                leaves_of(f, base + off, out);
            }
        }
        Ty::Array { elem, len } => {
            let align = glcc_mir::ty::ty_align(elem).max(1) as u64;
            let stride = elem.size_bytes().next_multiple_of(align).max(align);
            for i in 0..*len {
                leaves_of(elem, base + i * stride, out);
            }
        }
        t => out.push((
            base,
            t.size_bytes(),
            matches!(t, Ty::Float(glcc_mir::FloatKind::F32 | glcc_mir::FloatKind::F64 | glcc_mir::FloatKind::F128)),
        )),
    }
}

/// Whether `ty` is an aggregate crossing by reference (>16 bytes).
pub(crate) fn by_reference(ty: &Ty) -> bool {
    matches!(ty, Ty::Struct { .. }) && ty.size_bytes() > 16 && hfa_pieces(ty).is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glcc_mir::{FloatKind, Ty};

    fn strukt(fields: Vec<Ty>, offsets: Vec<u64>, size: u64) -> Ty {
        Ty::Struct { fields, offsets, size }
    }

    fn quad() -> Ty {
        Ty::Float(FloatKind::F128)
    }

    #[test]
    fn quad_structs_classify_as_hfa_in_v_registers() {
        // A single quad (possibly nested or behind a 1-element array
        // leaf) crosses in one q register, like Clang.
        let one = strukt(vec![quad()], vec![0], 16);
        assert_eq!(hfa_pieces(&one), Some(vec![16]));
        assert_eq!(Aapcs64.param_loc(0, 0, &one), ParamLoc::Regs([PReg::vec(0); 8], 1));
        assert_eq!(Aapcs64.ret_loc(&one), RetLoc::Regs([PReg::vec(0); 8], 1));

        let nested = strukt(vec![strukt(vec![quad()], vec![0], 16)], vec![0], 16);
        assert_eq!(hfa_pieces(&nested), Some(vec![16]));

        // Two and four quads stay HFAs (q0/q1..., past 16 bytes);
        // five members cross by reference and return through memory.
        let two = strukt(vec![quad(), quad()], vec![0, 16], 32);
        assert_eq!(hfa_pieces(&two), Some(vec![16, 16]));
        assert_eq!(
            Aapcs64.param_loc(1, 0, &two),
            ParamLoc::Regs(
                [
                    PReg::vec(0),
                    PReg::vec(1),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0)
                ],
                2
            )
        );
        assert_eq!(
            Aapcs64.ret_loc(&two),
            RetLoc::Regs(
                [
                    PReg::vec(0),
                    PReg::vec(1),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0),
                    PReg::vec(0)
                ],
                2
            )
        );
        let five = strukt(vec![quad(), quad(), quad(), quad(), quad()], vec![0, 16, 32, 48, 64], 80);
        assert_eq!(hfa_pieces(&five), None);
        assert!(by_reference(&five));
        assert_eq!(Aapcs64.ret_loc(&five), RetLoc::Memory);

        // Mixed contents are not HFAs even with a quad member.
        let mixed = strukt(vec![Ty::int(32), quad()], vec![0, 16], 32);
        assert_eq!(hfa_pieces(&mixed), None);
        assert!(by_reference(&mixed));
    }
}
