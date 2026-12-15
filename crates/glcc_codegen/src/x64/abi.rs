//! x86-64 calling conventions: SysV (Linux ELF) and Win64 (Windows
//! COFF). Both are rbp-frame conventions; they differ in which registers
//! carry arguments, how many stack slots precede the arguments, and
//! which registers a call may destroy.

use glcc_mir::Ty;

use crate::isa::{AbiImpl, ParamLoc, RegInfo, RetLoc};
use crate::machine::{MFunction, MInst, Operand, PReg, Reg, RegClass};

use super::regs;
use super::tables;
use super::tables::{Op, op_id};

/// SysV: scalars in integer/XMM registers, by-value aggregates as one
/// or two eightbyte pieces, stack for the rest, and the register-save
/// area `va_list` for variadic definitions.
pub struct SysV;

/// Win64: the first four arguments, whatever their class, take the next
/// of rcx/rdx/r8/r9 (integer) or xmm0-3 (floating), the caller reserves
/// a 32-byte shadow store, and everything after that rides the stack.
pub struct Win64;

impl AbiImpl for SysV {
    fn ret_loc(&self, ty: &Ty) -> RetLoc {
        match ty {
            Ty::Void => RetLoc::Void,
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => RetLoc::Reg(PReg::gpr(regs::RAX)),
            Ty::Bool => RetLoc::Reg(PReg::gpr(regs::RAX)),
            Ty::Float(_) => RetLoc::Reg(PReg::vec(0)),
            // A 16-byte vector is SSE class: both eightbytes live in
            // one XMM register (the psABI's `__m128` rule).
            Ty::Vector { .. } if ty.size_bytes() <= 16 => RetLoc::Reg(PReg::vec(0)),
            // A struct holding one vector is the same single-register
            // SSE value (the vector's second eightbyte is SSEUP).
            Ty::Struct { .. } if struct_is_vector(ty) => RetLoc::Reg(PReg::vec(0)),
            Ty::Struct { .. } | Ty::Array { .. } if ty.size_bytes() <= 16 => {
                let Some(pieces) = struct_pieces(ty) else {
                    return RetLoc::Memory;
                };
                // A lone quad crosses whole in one XMM register like
                // a vector (the eightbyte-piece marshaling below
                // would carry only its low half).
                if pieces.as_slice() == [(RegClass::Vec, 16)] {
                    return RetLoc::Reg(PReg::vec(0));
                }
                // SysV returns each eightbyte in its own class's next
                // return register: INTEGER pieces in rax then rdx,
                // SSE pieces in xmm0 then xmm1, independently — a
                // mixed aggregate is rax+xmm0, not memory.
                let mut pregs = [PReg::gpr(regs::RAX); 8];
                let (mut g, mut v) = (0usize, 0usize);
                for (i, (class, _)) in pieces.iter().enumerate() {
                    pregs[i] = if *class == RegClass::Gpr {
                        let p = [regs::RAX, regs::RDX][g];
                        g += 1;
                        PReg::gpr(p)
                    } else {
                        let p = PReg::vec(v as u8);
                        v += 1;
                        p
                    };
                }
                RetLoc::Regs(pregs, pieces.len() as u8)
            }
            Ty::Struct { .. } | Ty::Array { .. } => RetLoc::Memory,
            // A 16-byte integer is two INTEGER eightbytes: rax then rdx.
            Ty::Int { bits } if *bits <= 128 => RetLoc::Regs([
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RDX),
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RAX),
                PReg::gpr(regs::RAX),
            ], 2),
            Ty::WideInt { .. } if ty.size_bytes() <= 16 => RetLoc::Regs(
                [
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RDX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                ],
                2,
            ),
            // Wider wide integers return through the sret pointer.
            Ty::WideInt { .. } => RetLoc::Memory,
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
            Ty::Bool => self.param_loc(gp_used, fp_used, &Ty::Int { bits: 8 }),
            // SysV passes `long double` wholly on the stack, 16-byte
            // aligned; it never occupies an XMM argument register.
            Ty::Float(glcc_mir::FloatKind::F80) => ParamLoc::Stack,
            Ty::Float(_) => {
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // va_list decays to a pointer to the caller's tag; array
            // parameters decay to a pointer to the first element. Both
            // ride the integer registers.
            Ty::BuiltinVaList { .. } | Ty::Array { .. } => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // A vector consumes one SSE argument register whatever its
            // lane shape; both eightbytes share the one XMM register.
            Ty::Vector { .. } if ty.size_bytes() <= 16 => {
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::Struct { .. } if struct_is_vector(ty) => {
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // By-value aggregates: one or two eightbyte pieces with
            // per-eightbyte INTEGER/SSE classification (an eightbyte
            // containing any integer field is INTEGER).
            Ty::Struct { .. } if ty.size_bytes() <= 16 => {
                let Some(pieces) = struct_pieces(ty) else {
                    return ParamLoc::Stack;
                };
                if pieces.as_slice() == [(RegClass::Vec, 16)] {
                    return if fp_used < regs::VEC_ARG_REGS.len() {
                        ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                    } else {
                        ParamLoc::Stack
                    };
                }
                let gp_need = pieces.iter().filter(|(c, _)| *c == RegClass::Gpr).count();
                let fp_need = pieces.len() - gp_need;
                if gp_used + gp_need > regs::ARG_REGS.len() || fp_used + fp_need > regs::VEC_ARG_REGS.len() {
                    return ParamLoc::Stack;
                }
                let mut pregs = [regs::ARG_REGS[0]; 8];
                let (mut g, mut f) = (gp_used, fp_used);
                for (i, (class, _)) in pieces.iter().enumerate() {
                    pregs[i] = if *class == RegClass::Gpr {
                        let p = regs::ARG_REGS[g];
                        g += 1;
                        p
                    } else {
                        let p = regs::VEC_ARG_REGS[f];
                        f += 1;
                        p
                    };
                }
                ParamLoc::Regs(pregs, pieces.len() as u8)
            }
            // A 16-byte integer is two INTEGER eightbytes in successive
            // registers, and goes wholly on the stack when they run out.
            Ty::Int { bits } if *bits <= 128 => {
                let pieces = ty.size_bytes().div_ceil(8) as usize;
                if gp_used + pieces > regs::ARG_REGS.len() {
                    // Register pairs run out: wholly on the stack,
                    // like a wide integer.
                    return ParamLoc::Stack;
                }
                ParamLoc::Regs(
                    [
                        regs::ARG_REGS[gp_used],
                        regs::ARG_REGS[gp_used + 1],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                    ],
                    pieces as u8,
                )
            }
            Ty::WideInt { .. } if ty.size_bytes() <= 16 => {
                let pieces = ty.size_bytes().div_ceil(8) as usize;
                if gp_used + pieces > regs::ARG_REGS.len() {
                    return ParamLoc::Stack;
                }
                ParamLoc::Regs(
                    [
                        regs::ARG_REGS[gp_used],
                        regs::ARG_REGS[gp_used + 1],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                        regs::ARG_REGS[0],
                    ],
                    pieces as u8,
                )
            }
            // Larger aggregates travel on the stack, never split.
            Ty::Struct { .. } | Ty::WideInt { .. } => ParamLoc::Stack,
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
        PReg::gpr(regs::RAX)
    }

    fn vec_ret_reg(&self) -> PReg {
        PReg::vec(0)
    }

    fn caller_saved(&self) -> &'static [PReg] {
        regs::ALL_CALLER_SAVED
    }

    fn emit_prologue(&self, f: &mut MFunction) {
        prologue(f, &tables::REGINFO, false);
    }

    fn insert_epilogues(&self, f: &mut MFunction) {
        epilogues(f, &tables::REGINFO);
    }

    fn frameless_leaf(&self) -> bool {
        true
    }
}

impl AbiImpl for Win64 {
    fn ret_loc(&self, ty: &Ty) -> RetLoc {
        match ty {
            Ty::Void => RetLoc::Void,
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => RetLoc::Reg(PReg::gpr(regs::RAX)),
            Ty::Bool => RetLoc::Reg(PReg::gpr(regs::RAX)),
            Ty::Float(_) => RetLoc::Reg(PReg::vec(0)),
            // A vector comes back in xmm0.
            Ty::Vector { .. } if ty.size_bytes() <= 16 => RetLoc::Reg(PReg::vec(0)),
            // A struct that is one vector is not returned in registers:
            // the MS ABI hands vector-carrying aggregates back through
            // the caller's hidden pointer.
            Ty::Struct { .. } if struct_is_vector(ty) => RetLoc::Memory,
            // Up to 8 bytes come back in rax; 16 bytes in rax:rdx. Bigger
            // aggregates go through the caller's hidden pointer. Win64
            // has no SSE return class, so a float-only aggregate still
            // comes back in the integer register.
            Ty::Struct { .. } | Ty::Array { .. } if ty.size_bytes() <= 8 => RetLoc::Regs([PReg::gpr(regs::RAX); 8], 1),
            Ty::Struct { .. } | Ty::Array { .. } if ty.size_bytes() <= 16 => RetLoc::Regs(
                [
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RDX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                ],
                2,
            ),
            Ty::Struct { .. } | Ty::Array { .. } => RetLoc::Memory,
            // Win64 has no multi-register SSE/integer pair rule for
            // integers: a 16-byte integer returns in rax:rdx, like a
            // 16-byte struct.
            Ty::Int { bits } if *bits <= 128 => RetLoc::Regs([PReg::gpr(regs::RAX), PReg::gpr(regs::RDX), PReg::gpr(regs::RAX), PReg::gpr(regs::RAX), PReg::gpr(regs::RAX), PReg::gpr(regs::RAX), PReg::gpr(regs::RAX), PReg::gpr(regs::RAX)], 2),
            Ty::WideInt { .. } if ty.size_bytes() <= 8 => RetLoc::Regs([PReg::gpr(regs::RAX); 8], 1),
            Ty::WideInt { .. } if ty.size_bytes() <= 16 => RetLoc::Regs(
                [
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RDX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                ],
                2,
            ),
            Ty::WideInt { .. } => RetLoc::Memory,
            _ => panic!("glcc native backend: return type {ty:?} not yet supported"),
        }
    }

    fn param_loc(&self, gp_used: usize, fp_used: usize, ty: &Ty) -> ParamLoc {
        // Every argument, integer or floating, consumes one positional
        // slot, so the two counters add up to the argument's index.
        let position = gp_used + fp_used;
        if position >= regs::WIN64_ARG_REGS.len() {
            return ParamLoc::Stack;
        }
        match ty {
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::Bool => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::Float(_) => ParamLoc::Reg(regs::WIN64_VEC_ARG_REGS[position]),
            // The MS ABI passes vectors (and aggregates that are one
            // vector) by reference: the argument's slot carries the
            // address of a caller-made copy (see `aggregate_by_ref`).
            // Only __vectorcall puts them in XMM registers.
            Ty::Vector { .. } if ty.size_bytes() <= 16 => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::Struct { .. } if struct_is_vector(ty) => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::BuiltinVaList { .. } | Ty::Array { .. } => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::Struct { .. } if ty.size_bytes() <= 8 => ParamLoc::Regs([regs::WIN64_ARG_REGS[position]; 8], 1),
            // Wider aggregates arrive as a pointer to a caller-made copy
            // in this argument's slot (see `aggregate_by_ref`).
            Ty::Struct { .. } => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            // A 16-byte integer follows the same rule: one argument slot
            // holds the address of the caller's copy.
            Ty::WideInt { .. } if ty.size_bytes() <= 8 => ParamLoc::Regs([regs::WIN64_ARG_REGS[position]; 8], 1),
            Ty::WideInt { .. } => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            Ty::Int { bits } if *bits <= 128 => ParamLoc::Reg(regs::WIN64_ARG_REGS[position]),
            _ => panic!("glcc native backend: parameter type {ty:?} not yet supported"),
        }
    }

    fn arg_regs(&self) -> &'static [PReg] {
        regs::WIN64_ARG_REGS
    }

    fn vec_arg_regs(&self) -> &'static [PReg] {
        regs::WIN64_VEC_ARG_REGS
    }

    fn ret_reg(&self) -> PReg {
        PReg::gpr(regs::RAX)
    }

    fn vec_ret_reg(&self) -> PReg {
        PReg::vec(0)
    }

    fn caller_saved(&self) -> &'static [PReg] {
        regs::WIN64_CALLER_SAVED
    }

    fn emit_prologue(&self, f: &mut MFunction) {
        prologue(f, &tables::REGINFO_WIN64, true);
    }

    fn insert_epilogues(&self, f: &mut MFunction) {
        epilogues(f, &tables::REGINFO_WIN64);
    }

    fn frameless_leaf(&self) -> bool {
        true
    }

    fn shadow_space(&self) -> i64 {
        32
    }

    fn incoming_stack_base(&self) -> i64 {
        16 + 32
    }

    fn aggregate_by_ref(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Vector { .. } => true,
            Ty::Struct { .. } if struct_is_vector(ty) => true,
            Ty::Struct { .. } | Ty::WideInt { .. } => ty.size_bytes() > 8,
            Ty::Int { bits } => *bits > 64,
            _ => false,
        }
    }

    fn va_register_save_area(&self) -> bool {
        // `va_list` reads the caller's argument area directly instead of
        // a register save window.
        false
    }
}

/// Alignment of a stack-passed argument: a vector keeps its 16-byte
/// SSE alignment, everything else is at least 8-byte aligned.
pub(super) fn stack_arg_align(ty: &Ty) -> i64 {
    if matches!(ty, Ty::Vector { .. }) {
        ty.size_bytes().clamp(8, 16) as i64
    } else {
        glcc_mir::ty::ty_align(ty).max(1).max(8) as i64
    }
}

/// Frame-pointer prologue shared by both conventions: save rbp, point it
/// at the saved copy, push exactly the callee-saved registers the
/// function uses, then make room for the frame. Windows additionally
/// probes the frame (see [`probe_frame`]).
fn prologue(f: &mut MFunction, reginfo: &RegInfo, probe_stack: bool) {
    let saved = used_callee_saved(f, reginfo);
    let entry = &mut f.blocks[0];
    let mut pre = Vec::new();
    if f.frame.no_frame_pointer {
        // No frame pointer: push the callee-saved registers and pad
        // rsp back to the body's 16-alignment invariant (an even
        // push count leaves it off by 8).
        for p in &saved {
            pre.push(MInst::new(op_id(Op::Push), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*p))]));
        }
        let sub = if (8 * saved.len() as u64) % 16 == 0 { 8 } else { 0 };
        f.frame.stack_adjust = sub as u32;
        if sub > 0 {
            pre.push(rsp_sub(sub));
        }
        f.frame.saved_regs = saved.clone();
        f.frame.prologue_len = pre.len() as u32;
        entry.insts.splice(0..0, pre);
        return;
    }
    pre.push(MInst::new(op_id(Op::Push), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(PReg::gpr(regs::RBP)))]));
    pre.push(MInst::new(
        op_id(Op::MovRR),
        crate::machine::Width::W64,
        vec![Operand::Reg(Reg::P(PReg::gpr(regs::RBP))), Operand::Reg(Reg::P(PReg::gpr(regs::RSP)))],
    ));
    for p in &saved {
        pre.push(MInst::new(op_id(Op::Push), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*p))]));
    }
    // Keep rsp 16-aligned at call sites: an odd number of pushes (frame
    // pointer + callee-saved) leaves it off by 8, so pad the frame
    // subtraction to compensate.
    let pad = if (8 * (1 + saved.len() as u64)) % 16 == 0 { 8 } else { 0 };
    let sub = f.frame.frame_size as i64 + pad;
    f.frame.stack_adjust = sub as u32;
    if sub > 0 {
        if probe_stack {
            pre.extend(probe_frame(sub));
        } else {
            pre.push(rsp_sub(sub));
        }
    }
    f.frame.saved_regs = saved.clone();
    f.frame.prologue_len = pre.len() as u32;
    entry.insts.splice(0..0, pre);
}

fn rsp_sub(amount: i64) -> MInst {
    MInst::new(
        op_id(Op::SubI),
        crate::machine::Width::W64,
        vec![Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Imm(amount)],
    )
}

/// Allocate `size` bytes of frame in page-sized steps, touching each page
/// as it becomes the lowest one. Windows commits stack pages lazily and
/// only grows the stack when the single guard page is hit: one large
/// `sub rsp` jumps straight over the guard page, so the first body access
/// would land in reserved-but-uncommitted memory and fault. Linux and the
/// other ELF targets grow the stack on any in-range access, so their
/// prologues subtract the whole frame at once.
fn probe_frame(size: i64) -> Vec<MInst> {
    const PAGE: i64 = 4096;
    let mut insts = Vec::new();
    let mut left = size;
    while left > PAGE {
        insts.push(rsp_sub(PAGE));
        // Reading the newly lowest page is what commits it and moves the
        // guard page down for the next step. The touched bytes are part
        // of the frame and are written before use.
        insts.push(MInst::new(
            op_id(Op::CmpI),
            crate::machine::Width::W8,
            vec![
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::P(PReg::gpr(regs::RSP))),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                }),
                Operand::Imm(0),
            ],
        ));
        left -= PAGE;
    }
    insts.push(rsp_sub(left));
    insts
}

/// Epilogue shared by both conventions: drop the frame, pop the
/// callee-saved registers in reverse push order, restore rbp.
fn epilogues(f: &mut MFunction, reginfo: &RegInfo) {
    let saved = used_callee_saved(f, reginfo);
    for block in &mut f.blocks {
        for i in 0..block.insts.len() {
            if block.insts[i].op == crate::machine::OpId::RET {
                // Restore rsp to the callee-saved pushes (they sit
                // directly below the frame pointer), pop them in
                // reverse push order, then leave.
                let mut restore: Vec<MInst> = Vec::new();
                if f.frame.no_frame_pointer {
                    // Undo the prologue's alignment pad, then pop the
                    // callee-saved registers in reverse push order.
                    if f.frame.stack_adjust > 0 {
                        restore.push(MInst::new(
                            op_id(Op::AddI),
                            crate::machine::Width::W64,
                            vec![
                                Operand::Reg(Reg::P(PReg::gpr(regs::RSP))),
                                Operand::Reg(Reg::P(PReg::gpr(regs::RSP))),
                                Operand::Imm(f.frame.stack_adjust as i64),
                            ],
                        ));
                    }
                    restore.extend(
                        saved
                            .iter()
                            .rev()
                            .map(|p| MInst::new(op_id(Op::Pop), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*p))])),
                    );
                    block.insts.splice(i..i, restore);
                    break;
                }
                if !saved.is_empty() {
                    restore.push(MInst::new(
                        op_id(Op::Lea),
                        crate::machine::Width::W64,
                        vec![
                            Operand::Reg(Reg::P(PReg::gpr(regs::RSP))),
                            Operand::Mem(crate::machine::MemOperand {
                                base: Some(Reg::P(PReg::gpr(regs::RBP))),
                                index: None,
                                scale: 0,
                                disp: -(8 * saved.len() as i64),
                                sym: None,
                            }),
                        ],
                    ));
                }
                restore.extend(
                    saved
                        .iter()
                        .rev()
                        .map(|p| MInst::new(op_id(Op::Pop), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(*p))])),
                );
                restore.push(MInst::new(
                    op_id(Op::MovRR),
                    crate::machine::Width::W64,
                    vec![Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Reg(Reg::P(PReg::gpr(regs::RBP)))],
                ));
                restore.push(MInst::new(op_id(Op::Pop), crate::machine::Width::W64, vec![Operand::Reg(Reg::P(PReg::gpr(regs::RBP)))]));
                block.insts.splice(i..i, restore);
                break;
            }
        }
    }
}

/// The callee-saved registers this function actually uses (post-RA:
/// every live reference is a physical register). The frame layout
/// reserves space under the frame pointer for exactly these. Ordered by
/// the register file so the prologue and epilogue agree.
fn used_callee_saved(f: &MFunction, reginfo: &RegInfo) -> Vec<PReg> {
    let mut used = [false; 32];
    let mut scan = |r: &Reg| {
        if let Reg::P(p) = r
            && reginfo.info(*p).callee_saved
        {
            used[p.hw as usize] = true;
        }
    };
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(blob) = &inst.asm {
                // Registers the template clobbers or mentions need the
                // caller's value saved across the function.
                for &p in &blob.clobbers {
                    scan(&Reg::P(p));
                }
            }
            for op in &inst.ops {
                match op {
                    Operand::Reg(r) | Operand::FixedReg(r, _) => scan(r),
                    Operand::Mem(m) => {
                        if let Some(r) = m.base {
                            scan(&r);
                        }
                        if let Some(r) = m.index {
                            scan(&r);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    reginfo
        .pregs
        .iter()
        .filter(|p| p.callee_saved && p.preg.class == RegClass::Gpr && used[p.preg.hw as usize])
        .map(|p| p.preg)
        .collect()
}

/// A 16-byte aggregate whose only contents are one vector (possibly
/// wrapped in single-field structs). The psABI classifies the vector's
/// second eightbyte SSEUP, so the whole aggregate travels in one XMM
/// register, unlike a two-float struct (two XMM registers).
fn struct_is_vector(ty: &Ty) -> bool {
    match ty {
        Ty::Vector { .. } => true,
        Ty::Struct { fields, size, .. } => *size == 16 && fields.len() == 1 && matches!(fields[0], Ty::Vector { .. } | Ty::Struct { .. }) && struct_is_vector(&fields[0]),
        _ => false,
    }
}

/// SysV eightbyte classification of a small by-value struct: for each
/// 8-byte chunk, SSE if any floating or vector field overlaps it, else
/// INTEGER (integer wins ties). `None` when the layout is not
/// representable.
pub(crate) fn struct_pieces(ty: &Ty) -> Option<Vec<(crate::machine::RegClass, u64)>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Leaf {
        Int,
        Sse,
        Quad,
        Memory,
    }
    fn leaves(ty: &Ty, base: u64, out: &mut Vec<(u64, u64, Leaf)>) {
        match ty {
            Ty::WasmGcStruct { .. } | Ty::WasmGcArray { .. } | Ty::WasmGcRef { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
            Ty::Bool | Ty::Int { .. } | Ty::WideInt { .. } | Ty::Ptr { .. } => out.push((base, ty.size_bytes(), Leaf::Int)),
            Ty::Float(glcc_mir::FloatKind::F32) | Ty::Float(glcc_mir::FloatKind::F64) => out.push((base, ty.size_bytes(), Leaf::Sse)),
            Ty::Float(glcc_mir::FloatKind::F128) => out.push((base, 16, Leaf::Quad)),
            Ty::Float(glcc_mir::FloatKind::F80) | Ty::Void | Ty::BuiltinVaList { .. } => out.push((base, 1, Leaf::Memory)),
            Ty::Float(_) => out.push((base, ty.size_bytes(), Leaf::Int)),
            Ty::Vector { elem, .. } => out.push((base, ty.size_bytes(), if matches!(**elem, Ty::Float(_)) { Leaf::Sse } else { Leaf::Int })),
            Ty::Array { elem, len } => {
                let stride = elem.size_bytes();
                for i in 0..*len {
                    leaves(elem, base + i * stride, out);
                }
            }
            Ty::Struct { fields, offsets, .. } => {
                for (field, off) in fields.iter().zip(offsets.iter()) {
                    leaves(field, base + off, out);
                }
            }
        }
    }
    let size = ty.size_bytes();
    let mut lv: Vec<(u64, u64, Leaf)> = Vec::new();
    leaves(ty, 0, &mut lv);
    // A lone quad rides in one XMM register, never split (the
    // Cranelift backend's rule, matching GCC's __float128 handling).
    if lv.len() == 1 && lv[0] == (0, 16, Leaf::Quad) {
        return Some(vec![(RegClass::Vec, 16)]);
    }
    // Any x87 leaf poisons the aggregate to memory class, and a quad
    // leaf in a multi-field aggregate does the same: neither eightbyte
    // voting nor register pairs describe them (SysV classify_alg:
    // F80 fields are MEMORY, and __float128 does not fit the
    // eightbyte rules outside the lone-quad case).
    if lv.iter().any(|(_, _, c)| matches!(c, Leaf::Memory | Leaf::Quad)) {
        return None;
    }
    let n = size.div_ceil(8) as usize;
    if n > 2 {
        return None;
    }
    let mut classes: Vec<Option<Leaf>> = vec![None; n];
    for (off, len, class) in &lv {
        for i in 0..n {
            let start = (i * 8) as u64;
            if *off < start + 8 && off + len > start && (*class == Leaf::Int || classes[i].is_none()) {
                classes[i] = Some(*class);
            }
        }
    }
    let mut pieces = Vec::with_capacity(n);
    for (i, class) in classes.iter().enumerate() {
        let Some(class) = class else { return None };
        pieces.push((
            if *class == Leaf::Int { RegClass::Gpr } else { RegClass::Vec },
            (size - (i * 8) as u64).min(8),
        ));
    }
    Some(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{AbiImpl, ParamLoc, RetLoc};
    use crate::machine::RegClass;

    fn aggregate(size: u64, fields: Vec<Ty>, offsets: Vec<u64>) -> Ty {
        Ty::Struct { fields, offsets, size }
    }

    fn int(bits: u32) -> Ty {
        Ty::Int { bits }
    }

    fn float(kind: glcc_mir::FloatKind) -> Ty {
        Ty::Float(kind)
    }

    #[test]
    fn win64_returns_aggregates_in_registers_up_to_sixteen_bytes() {
        let win = Win64;
        assert_eq!(win.ret_loc(&int(32)), RetLoc::Reg(PReg::gpr(regs::RAX)));
        assert_eq!(win.ret_loc(&float(glcc_mir::FloatKind::F64)), RetLoc::Reg(PReg::vec(0)));

        let one = aggregate(8, vec![int(64)], vec![0]);
        assert_eq!(win.ret_loc(&one), RetLoc::Regs([PReg::gpr(regs::RAX); 8], 1));

        // Win64 has no SSE aggregate return class: a float-only struct
        // still comes back in the integer registers.
        let two_floats = aggregate(16, vec![float(glcc_mir::FloatKind::F64); 2], vec![0, 8]);
        assert_eq!(
            win.ret_loc(&two_floats),
            RetLoc::Regs(
                [
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RDX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX)
                ],
                2
            )
        );

        assert_eq!(win.ret_loc(&aggregate(24, vec![int(64); 3], vec![0, 8, 16])), RetLoc::Memory);
    }

    #[test]
    fn win64_assigns_one_positional_slot_per_argument() {
        let win = Win64;
        assert_eq!(win.param_loc(0, 0, &int(32)), ParamLoc::Reg(PReg::gpr(regs::RCX)));
        // The second argument is the second slot whether it is integer
        // or floating; the two counters sum to the argument index.
        assert_eq!(win.param_loc(1, 0, &int(32)), ParamLoc::Reg(PReg::gpr(regs::RDX)));
        assert_eq!(win.param_loc(1, 0, &float(glcc_mir::FloatKind::F64)), ParamLoc::Reg(PReg::vec(1)));
        assert_eq!(win.param_loc(2, 1, &int(64)), ParamLoc::Reg(PReg::gpr(regs::R9)));
        assert_eq!(win.param_loc(4, 0, &int(32)), ParamLoc::Stack);
    }

    #[test]
    fn win64_passes_aggregates_by_reference_above_eight_bytes() {
        let win = Win64;
        let small = aggregate(8, vec![int(64)], vec![0]);
        assert!(!win.aggregate_by_ref(&small));
        assert_eq!(win.param_loc(0, 0, &small), ParamLoc::Regs([PReg::gpr(regs::RCX); 8], 1));

        let wide = aggregate(16, vec![int(64); 2], vec![0, 8]);
        assert!(win.aggregate_by_ref(&wide));
        assert_eq!(win.param_loc(1, 0, &wide), ParamLoc::Reg(PReg::gpr(regs::RDX)));
    }

    #[test]
    fn sysv_classifies_into_integer_and_sse_pieces() {
        let sysv = SysV;
        let floats = aggregate(16, vec![float(glcc_mir::FloatKind::F64); 2], vec![0, 8]);
        assert_eq!(
            sysv.ret_loc(&floats),
            RetLoc::Regs(
                [
                    PReg::vec(0),
                    PReg::vec(1),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX)
                ],
                2
            )
        );
        let pieces = struct_pieces(&floats).expect("representable");
        assert_eq!(pieces.iter().map(|(c, _)| *c).collect::<Vec<_>>(), vec![RegClass::Vec, RegClass::Vec]);

        // An integer overlapping an eightbyte makes it INTEGER.
        let mixed = aggregate(16, vec![int(32), float(glcc_mir::FloatKind::F64)], vec![0, 8]);
        let pieces = struct_pieces(&mixed).expect("representable");
        assert_eq!(pieces.iter().map(|(c, _)| *c).collect::<Vec<_>>(), vec![RegClass::Gpr, RegClass::Vec]);

        // A mixed INTEGER+SSE return is rax+xmm0, not memory.
        match sysv.ret_loc(&mixed) {
            RetLoc::Regs(pregs, 2) => {
                assert_eq!(pregs[0], PReg::gpr(regs::RAX));
                assert_eq!(pregs[1], PReg::vec(0));
            }
            other => panic!("expected mixed register return, got {other:?}"),
        }

        // A lone quad rides whole in one XMM register, both ways.
        let quad = aggregate(16, vec![float(glcc_mir::FloatKind::F128)], vec![0]);
        assert_eq!(struct_pieces(&quad), Some(vec![(RegClass::Vec, 16)]));
        assert_eq!(sysv.ret_loc(&quad), RetLoc::Reg(PReg::vec(0)));
        assert_eq!(sysv.param_loc(0, 0, &quad), ParamLoc::Reg(regs::VEC_ARG_REGS[0]));

        // An x87 leaf (direct or nested) poisons the aggregate to
        // memory/stack; a quad leaf beside other fields does too.
        let ld = aggregate(16, vec![float(glcc_mir::FloatKind::F80)], vec![0]);
        assert_eq!(struct_pieces(&ld), None);
        assert_eq!(sysv.ret_loc(&ld), RetLoc::Memory);
        assert_eq!(sysv.param_loc(0, 0, &ld), ParamLoc::Stack);
        let nested = aggregate(24, vec![aggregate(16, vec![float(glcc_mir::FloatKind::F80)], vec![0])], vec![0]);
        assert_eq!(struct_pieces(&nested), None);
        let quad_mixed = aggregate(24, vec![float(glcc_mir::FloatKind::F128), int(64)], vec![0, 16]);
        assert_eq!(struct_pieces(&quad_mixed), None);
    }

    #[test]
    fn sysv_passes_vectors_in_one_sse_register() {
        let sysv = SysV;
        let v = Ty::Vector {
            elem: Box::new(int(32)),
            lanes: 4,
        };
        assert_eq!(sysv.ret_loc(&v), RetLoc::Reg(PReg::vec(0)));
        assert_eq!(sysv.param_loc(0, 0, &v), ParamLoc::Reg(regs::VEC_ARG_REGS[0]));
        assert_eq!(sysv.param_loc(0, 1, &v), ParamLoc::Reg(regs::VEC_ARG_REGS[1]));
        assert_eq!(sysv.param_loc(0, regs::VEC_ARG_REGS.len(), &v), ParamLoc::Stack);

        // A struct that is exactly one vector shares the single
        // register: the vector's second eightbyte is SSEUP. Wrapping it
        // in another struct changes nothing.
        let s = aggregate(16, vec![v], vec![0]);
        assert_eq!(sysv.ret_loc(&s), RetLoc::Reg(PReg::vec(0)));
        assert_eq!(sysv.param_loc(0, 0, &s), ParamLoc::Reg(regs::VEC_ARG_REGS[0]));
        let wrapped = aggregate(16, vec![s], vec![0]);
        assert_eq!(sysv.ret_loc(&wrapped), RetLoc::Reg(PReg::vec(0)));
        assert_eq!(sysv.param_loc(0, 0, &wrapped), ParamLoc::Reg(regs::VEC_ARG_REGS[0]));
    }

    #[test]
    fn array_returns_classify_like_structs() {
        // A returned union lowered to its array member (the kernel's
        // cpuid_1_eax shape): four bytes return in rax.
        let bytes4 = Ty::Array { elem: Box::new(int(8)), len: 4 };
        assert_eq!(SysV.ret_loc(&bytes4), RetLoc::Regs([PReg::gpr(regs::RAX); 8], 1));
        assert_eq!(Win64.ret_loc(&bytes4), RetLoc::Regs([PReg::gpr(regs::RAX); 8], 1));

        let floats = Ty::Array { elem: Box::new(float(glcc_mir::FloatKind::F64)), len: 2 };
        assert_eq!(
            SysV.ret_loc(&floats),
            RetLoc::Regs(
                [
                    PReg::vec(0),
                    PReg::vec(1),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX),
                    PReg::gpr(regs::RAX)
                ],
                2
            )
        );

        let big = Ty::Array { elem: Box::new(int(8)), len: 24 };
        assert_eq!(SysV.ret_loc(&big), RetLoc::Memory);
        assert_eq!(Win64.ret_loc(&big), RetLoc::Memory);
    }

    #[test]
    fn win64_passes_vectors_by_reference() {
        let win = Win64;
        let v = Ty::Vector {
            elem: Box::new(int(32)),
            lanes: 4,
        };
        // The MS ABI hands vectors back in xmm0 but passes them by
        // reference in the argument's integer slot.
        assert_eq!(win.ret_loc(&v), RetLoc::Reg(PReg::vec(0)));
        assert!(win.aggregate_by_ref(&v));
        assert_eq!(win.param_loc(0, 0, &v), ParamLoc::Reg(regs::WIN64_ARG_REGS[0]));
        assert_eq!(win.param_loc(1, 0, &v), ParamLoc::Reg(regs::WIN64_ARG_REGS[1]));
        assert_eq!(win.param_loc(4, 0, &v), ParamLoc::Stack);

        // A struct that is exactly one vector follows the same rule, and
        // returns through the caller's hidden pointer.
        let s = aggregate(16, vec![v], vec![0]);
        assert_eq!(win.ret_loc(&s), RetLoc::Memory);
        assert!(win.aggregate_by_ref(&s));
        assert_eq!(win.param_loc(0, 0, &s), ParamLoc::Reg(regs::WIN64_ARG_REGS[0]));
        let wrapped = aggregate(16, vec![s], vec![0]);
        assert_eq!(win.ret_loc(&wrapped), RetLoc::Memory);
        assert_eq!(win.param_loc(0, 0, &wrapped), ParamLoc::Reg(regs::WIN64_ARG_REGS[0]));
    }

    #[test]
    fn win64_register_file_keeps_xmm6_plus_for_the_callee() {
        let info = &*tables::REGINFO_WIN64;
        assert!(info.pregs.iter().any(|p| p.preg == PReg::gpr(regs::RDI) && p.callee_saved));
        assert!(info.pregs.iter().any(|p| p.preg == PReg::gpr(regs::RSI) && p.callee_saved));
        assert!(info.pregs.iter().any(|p| p.preg == PReg::vec(4) && p.allocatable));
        assert!(info.pregs.iter().any(|p| p.preg == PReg::vec(5) && !p.allocatable));
    }
}
