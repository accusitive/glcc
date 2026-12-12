//! RISC-V instruction encoding: fixed 32-bit little-endian words.
//! Multi-word expansions (constant materialization, out-of-range
//! load/store displacements, long branches with a `jal` trampoline,
//! the CAS loop) are emitted directly; scratch registers t5/t6
//! (non-allocatable) carry the intermediate values.

use crate::isa::{EncOut, RelocReq};
use crate::machine::{MFunction, MInst, MemOperand, Operand, Reg, RelocKind, SymOperand, Width};

use super::cond;
use super::regs;
use super::tables::{Op, op_of};

const OPC_OP_IMM: u32 = 0x13;
const OPC_OP_IMM32: u32 = 0x1b;
const OPC_OP: u32 = 0x33;
const OPC_OP32: u32 = 0x3b;
const OPC_LOAD: u32 = 0x03;
const OPC_STORE: u32 = 0x23;
const OPC_BR: u32 = 0x63;
const OPC_LUI: u32 = 0x37;
const OPC_AUIPC: u32 = 0x17;
const OPC_JAL: u32 = 0x6f;
const OPC_JALR: u32 = 0x67;
const OPC_SYSTEM: u32 = 0x73;
const OPC_FP_LOAD: u32 = 0x07;
const OPC_FP_STORE: u32 = 0x27;
const OPC_FP_OP: u32 = 0x53;

fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opc: u32) -> u32 {
    // rs2 carries both register numbers (5 bits) and RV64 shift
    // amounts (6 bits, bits[25:20]): mask to 6 bits.
    (funct7 << 25) | ((rs2 & 63) << 20) | ((rs1 & 31) << 15) | (funct3 << 12) | ((rd & 31) << 7) | opc
}
fn enc_i(imm12: i64, rs1: u32, funct3: u32, rd: u32, opc: u32) -> u32 {
    (((imm12 as u32) & 0xfff) << 20) | ((rs1 & 31) << 15) | (funct3 << 12) | ((rd & 31) << 7) | opc
}
fn enc_s(imm12: i64, rs2: u32, rs1: u32, funct3: u32, opc: u32) -> u32 {
    let imm = imm12 as u32;
    (((imm >> 5) & 0x7f) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | opc
}
fn enc_b(imm13: i64, rs2: u32, rs1: u32, funct3: u32, opc: u32) -> u32 {
    let imm = imm13 as u32;
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3f) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xf) << 8)
        | (((imm >> 11) & 1) << 7)
        | opc
}
fn enc_u(imm20: u32, rd: u32, opc: u32) -> u32 {
    ((imm20 & 0xfffff) << 12) | ((rd & 31) << 7) | opc
}
fn enc_j(imm21: i64, rd: u32, opc: u32) -> u32 {
    let imm = imm21 as u32;
    (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3ff) << 21) | (((imm >> 11) & 1) << 20) | (((imm >> 12) & 0xff) << 12) | ((rd & 31) << 7) | opc
}

fn word(out: &mut EncOut, w: u32) {
    out.bytes.extend_from_slice(&w.to_le_bytes());
}

fn ops_reg(inst: &MInst, slot: usize) -> u32 {
    match &inst.ops[slot] {
        Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => p.hw as u32,
        other => panic!("glcc native backend: riscv operand {other:?} was not allocated"),
    }
}

fn ops_imm(inst: &MInst, slot: usize) -> i64 {
    match &inst.ops[slot] {
        Operand::Imm(v) => *v,
        other => panic!("glcc native backend: riscv operand {other:?} is not an immediate"),
    }
}

fn fits12(v: i64) -> bool {
    (-2048..=2047).contains(&v)
}

/// `li` via the digit method including the terminating 0/-1 chunk.
fn li(out: &mut EncOut, rd: u32, value: i64) {
    if fits12(value) {
        word(out, enc_i(value, 0, 0, rd, OPC_OP_IMM));
        return;
    }
    // Collect signed digits until the remainder is 0 (then exactly
    // `value`) — subtraction of each digit makes the remainder
    // shrink by 12 bits each step and reach 0 or -1 within 6 steps.
    // When it reaches -1, append it as a final digit: value equals
    // sum c_i<<12i - 1<<(12*n) with n digits so far, which the
    // emit loop realizes by starting from addi rd,zero,-1 at the
    // top position.
    let mut digits: Vec<i64> = Vec::new();
    let mut rest = value;
    while rest != 0 && rest != -1 {
        let c = {
            let v = rest & 0xfff;
            if v & 0x800 != 0 {
                v - 0x1000
            } else {
                v
            }
        };
        digits.push(c);
        rest = (rest - c) >> 12;
    }
    if rest == -1 {
        digits.push(-1);
    }
    let n = digits.len();
    for i in (0..n).rev() {
        let c = digits[i];
        if i == n - 1 {
            word(out, enc_i(c, 0, 0, rd, OPC_OP_IMM));
        } else {
            word(out, enc_r(0, 12, rd, 1, rd, OPC_OP_IMM));
            if c != 0 {
                word(out, enc_i(c, rd, 0, rd, OPC_OP_IMM));
            }
        }
    }
}

fn is_w32(width: Width) -> bool {
    matches!(width, Width::W8 | Width::W16 | Width::W32)
}

/// Effective base register and 12-bit displacement for a memory
/// operand, expanding index/disp into the scratch registers first.
/// Returns (base_hw, disp12). The expansion reads `index` before
/// clobbering anything and never touches allocatable registers.
fn addr_expand(out: &mut EncOut, m: &MemOperand) -> (u32, i64) {
    let base = match m.base {
        Some(Reg::P(p)) => p.hw as u32,
        other => panic!("glcc native backend: riscv unresolved mem base {other:?}"),
    };
    let index = match m.index {
        Some(Reg::P(p)) => Some(p.hw as u32),
        Some(other) => panic!("glcc native backend: riscv unresolved mem index {other:?}"),
        None => None,
    };
    let mut cur = base;
    if let Some(ix) = index {
        // scaled index into IP1 when needed
        let ixr = if m.scale > 0 {
            word(out, enc_r(0, m.scale as u32, ix, 1, regs::IP1 as u32, OPC_OP_IMM));
            regs::IP1 as u32
        } else {
            ix
        };
        word(out, enc_r(0, ixr, cur, 0, regs::IP0 as u32, OPC_OP));
        cur = regs::IP0 as u32;
    }
    if fits12(m.disp) {
        (cur, m.disp)
    } else {
        li(out, regs::IP1 as u32, m.disp);
        word(out, enc_r(0, regs::IP1 as u32, cur, 0, regs::IP0 as u32, OPC_OP));
        (regs::IP0 as u32, 0)
    }
}

fn reloc_pair(out: &mut EncOut, at: u32, sym: crate::machine::SymOperand, addend: i64) {
    let mut hi = sym.clone();
    hi.reloc = RelocKind::RvPcrelHi20;
    out.relocs.push(RelocReq {
        at,
        size: 4,
        pcrel: true,
        addend,
        local: None,
        sym: hi,
    });
    let mut lo = sym;
    lo.reloc = RelocKind::RvPcrelLo12I;
    out.relocs.push(RelocReq {
        at: at + 4,
        size: 4,
        pcrel: false,
        addend,
        local: None,
        sym: lo,
    });
}

fn load_funct3(width: Width, signed: bool) -> u32 {
    match (width, signed) {
        (Width::W8, true) => 0,
        (Width::W16, true) => 1,
        (Width::W32, true) => 2,
        (Width::W64, _) => 3,
        (Width::W8, false) => 4,
        (Width::W16, false) => 5,
        (Width::W32, false) => 6,
        _ => unreachable!("load width"),
    }
}

fn store_funct3(width: Width) -> u32 {
    match width {
        Width::W8 => 0,
        Width::W16 => 1,
        Width::W32 => 2,
        Width::W64 => 3,
        _ => unreachable!("store width"),
    }
}

/// Encode one post-RA instruction.
pub fn encode(f: &MFunction, inst: &MInst, out: &mut EncOut) {
    if inst.op.is_pseudo() {
        return match inst.op {
            crate::machine::OpId::MOVE => move_encoded(f, inst, out),
            crate::machine::OpId::NOP => {}
            crate::machine::OpId::RET => word(out, enc_i(0, regs::RA as u32, 0, 0, OPC_JALR)), // ret
            crate::machine::OpId::UNREACHABLE => word(out, 0x00100073),                      // ebreak
            #[cfg(not(feature = "inline-asm"))]
            crate::machine::OpId::ASM => {
                panic!("glcc native backend: inline asm is disabled in this build (glcc_codegen `inline-asm` feature)");
            }
            #[cfg(feature = "inline-asm")]
            crate::machine::OpId::ASM => {
                super::asm::encode_asm(inst, out);
            }
            crate::machine::OpId::JMP => {
                let target = inst.branch.as_ref().expect("JMP branch").targets[0];
                if inst.fallthrough == Some(target) {
                    return;
                }
                word(out, enc_j(0, 0, OPC_JAL));
                out.block_refs.push((0, target));
            }
            other => panic!("glcc native backend: cannot encode pseudo op {other:?}"),
        };
    }

    match op_of(inst.op) {
        Op::MovRR => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_i(0, s, 0, d, OPC_OP_IMM));
        }
        Op::Const64 => {
            let d = ops_reg(inst, 0);
            let v = ops_imm(inst, 1);
            let v = if matches!(inst.width, Width::W32) {
                (v as u32) as i64
            } else {
                v
            };
            li(out, d, v);
        }
        Op::Lea => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: lea without a memory operand") };
            if let Some(sym) = &m.sym {
                word(out, enc_u(0, d, OPC_AUIPC));
                word(out, enc_i(0, d, 0, d, OPC_OP_IMM));
                reloc_pair(out, 0, sym.clone(), m.disp);
                return;
            }
            let (base, disp) = addr_expand(out, m);
            word(out, enc_i(disp, base, 0, d, OPC_OP_IMM));
        }
        Op::LeaGot => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: lea.got without a memory operand") };
            let Some(sym) = &m.sym else { panic!("glcc native backend: lea.got without a symbol") };
            word(out, enc_u(0, d, OPC_AUIPC));
            let mut lo = sym.clone();
            lo.reloc = RelocKind::RvPcrelLo12I;
            let mut hi = sym.clone();
            hi.reloc = RelocKind::RvGotHi20;
            out.relocs.push(RelocReq {
                at: 0,
                size: 4,
                pcrel: true,
                addend: m.disp,
                local: None,
                sym: hi,
            });
            word(out, enc_i(0, d, 3, d, OPC_LOAD)); // ld d, 0(d)
            out.relocs.push(RelocReq {
                at: 4,
                size: 4,
                pcrel: false,
                addend: m.disp,
                local: None,
                sym: lo,
            });
        }
        Op::LeaTlsIe => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: lea.tlsie without a memory operand") };
            let Some(sym) = &m.sym else { panic!("glcc native backend: lea.tlsie without a symbol") };
            word(out, enc_u(0, d, OPC_AUIPC));
            let mut lo = sym.clone();
            lo.reloc = RelocKind::RvPcrelLo12I;
            let mut hi = sym.clone();
            hi.reloc = RelocKind::RvTlsGotHi20;
            out.relocs.push(RelocReq {
                at: 0,
                size: 4,
                pcrel: true,
                addend: m.disp,
                local: None,
                sym: hi,
            });
            word(out, enc_i(0, d, 3, d, OPC_LOAD));
            out.relocs.push(RelocReq {
                at: 4,
                size: 4,
                pcrel: false,
                addend: m.disp,
                local: None,
                sym: lo,
            });
            word(out, enc_r(0, regs::TP as u32, d, 0, d, OPC_OP)); // add d, d, tp
        }
        Op::Load => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: load without a memory operand") };
            let (base, disp) = addr_expand(out, m);
            word(out, enc_i(disp, base, load_funct3(inst.width, false), d, OPC_LOAD));
        }
        Op::LoadS => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: load without a memory operand") };
            let (base, disp) = addr_expand(out, m);
            word(out, enc_i(disp, base, load_funct3(inst.width, true), d, OPC_LOAD));
        }
        Op::Store => {
            let s = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: store without a memory operand") };
            let (base, disp) = addr_expand(out, m);
            word(out, enc_s(disp, s, base, store_funct3(inst.width), OPC_STORE));
        }
        Op::AddRR | Op::SubRR | Op::AndRR | Op::OrRR | Op::EorRR | Op::MulRR | Op::SdivRR | Op::UdivRR | Op::Srem | Op::Urem | Op::SmulhRR
        | Op::UmulhRR | Op::ShlRR | Op::LshrRR | Op::AsrRR | Op::SltRR | Op::SltuRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let w = is_w32(inst.width) && !matches!(op_of(inst.op), Op::AndRR | Op::OrRR | Op::EorRR | Op::SltRR | Op::SltuRR);
            let opc = if w { OPC_OP32 } else { OPC_OP };
            let (f7, f3) = match op_of(inst.op) {
                Op::AddRR => (0, 0),
                Op::SubRR => (0x20, 0),
                Op::AndRR => (0, 7),
                Op::OrRR => (0, 6),
                Op::EorRR => (0, 4),
                Op::MulRR => (1, 0),
                Op::SdivRR => (1, 4),
                Op::UdivRR => (1, 5),
                Op::Srem => (1, 6),
                Op::Urem => (1, 7),
                Op::SmulhRR => (1, 1),
                Op::UmulhRR => (1, 3),
                Op::ShlRR => (0, 1),
                Op::LshrRR => (0, 5),
                Op::AsrRR => (0x20, 5),
                Op::SltRR => (0, 2),
                Op::SltuRR => (0, 3),
                _ => unreachable!(),
            };
            word(out, enc_r(f7, b, a, f3, d, opc));
        }
        Op::AddI => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let v = ops_imm(inst, 2);
            let opc = if is_w32(inst.width) { OPC_OP_IMM32 } else { OPC_OP_IMM };
            if fits12(v) {
                word(out, enc_i(v, a, 0, d, opc));
            } else {
                li(out, regs::IP0 as u32, v);
                word(out, enc_r(0, regs::IP0 as u32, a, 0, d, if is_w32(inst.width) { OPC_OP32 } else { OPC_OP }));
            }
        }
        Op::SubI => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let v = ops_imm(inst, 2);
            if fits12(-v) {
                let opc = if is_w32(inst.width) { OPC_OP_IMM32 } else { OPC_OP_IMM };
                word(out, enc_i(-v, a, 0, d, opc));
            } else {
                li(out, regs::IP0 as u32, v);
                word(out, enc_r(0x20, regs::IP0 as u32, a, 0, d, if is_w32(inst.width) { OPC_OP32 } else { OPC_OP }));
            }
        }
        Op::MulI => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let v = ops_imm(inst, 2);
            li(out, regs::IP0 as u32, v);
            word(out, enc_r(1, regs::IP0 as u32, a, 0, d, if is_w32(inst.width) { OPC_OP32 } else { OPC_OP }));
        }
        Op::AndI | Op::OrI | Op::EorI | Op::SltiI | Op::SltiuI => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let v = ops_imm(inst, 2);
            let f3 = match op_of(inst.op) {
                Op::AndI => 7,
                Op::OrI => 6,
                Op::EorI => 4,
                Op::SltiI => 2,
                _ => 3,
            };
            if fits12(v) {
                word(out, enc_i(v, a, f3, d, OPC_OP_IMM));
            } else {
                li(out, regs::IP0 as u32, v);
                word(out, enc_r(0, regs::IP0 as u32, a, f3, d, OPC_OP));
            }
        }
        Op::ShlI | Op::LshrI | Op::AsrI => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let mut sh = ops_imm(inst, 2) as u32;
            let w = is_w32(inst.width);
            if w {
                sh &= 31;
            } else {
                sh &= 63;
            }
            let inst_op = op_of(inst.op);
            let f3 = if matches!(inst_op, Op::ShlI) { 1 } else { 5 };
            let f7 = if matches!(inst_op, Op::AsrI) { 0x20 } else { 0 };
            let opc = if w { OPC_OP_IMM32 } else { OPC_OP_IMM };
            word(out, enc_r(f7, sh, a, f3, d, opc));
        }
        Op::Neg => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_r(0x20, s, 0, 0, d, if is_w32(inst.width) { OPC_OP32 } else { OPC_OP }));
        }
        Op::Not => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_i(-1, s, 4, d, OPC_OP_IMM));
        }
        Op::Sxtb | Op::Sxth | Op::Sxtw | Op::Uxtb | Op::Uxth => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let sh = match op_of(inst.op) {
                Op::Sxtb | Op::Uxtb => 56,
                Op::Sxth | Op::Uxth => 48,
                _ => 32,
            };
            word(out, enc_r(0, sh, s, 1, d, OPC_OP_IMM));
            let f7 = if matches!(op_of(inst.op), Op::Sxtb | Op::Sxth | Op::Sxtw) { 0x20 } else { 0 };
            word(out, enc_r(f7, sh, d, 5, d, OPC_OP_IMM));
        }
        Op::BrCond => {
            // b<pred> a, b, +8 ; jal zero, else ; jal zero, then
            let (a0, b0) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let pred = ops_imm(inst, 2);
            // Predicates without a direct form swap the operands.
            let (f3, swap) = br_funct3(pred);
            let (a, b) = if swap { (b0, a0) } else { (a0, b0) };
            let f3 = f3 as u32;
            let targets = &inst.branch.as_ref().expect("BrCond branch").targets;
            word(out, enc_b(8, b, a, f3, OPC_BR));
            word(out, enc_j(0, 0, OPC_JAL));
            out.block_refs.push((4, targets[1]));
            word(out, enc_j(0, 0, OPC_JAL));
            out.block_refs.push((8, targets[0]));
        }
        Op::Bl => {
            let Some(Operand::Sym(sym)) = inst.ops.iter().find_map(|o| match o { Operand::Sym(s) => Some(o), _ => None }) else { panic!("glcc native backend: call without a symbol operand") };
            word(out, enc_u(0, regs::RA as u32, OPC_AUIPC));
            word(out, enc_i(0, regs::RA as u32, 0, regs::RA as u32, OPC_JALR));
            out.relocs.push(RelocReq {
                at: 0,
                size: 8,
                pcrel: true,
                addend: sym.addend,
                local: None,
                sym: SymOperand {
                    target: sym.target.clone(),
                    reloc: RelocKind::RvCallPlt,
                    addend: sym.addend,
                },
            });
        }
        Op::Blr => {
            // Call operands are dynamic (result/argument pins around
            // the target): the callee is the one plain register
            // operand, pinned to the non-allocatable IP0 by selection.
            let rs = inst
                .ops
                .iter()
                .find_map(|o| match o {
                    Operand::Reg(Reg::P(p)) => Some(p.hw as u32),
                    _ => None,
                })
                .expect("blr without a register callee");
            word(out, enc_i(0, rs, 0, regs::RA as u32, OPC_JALR));
        }
        Op::Fence => {
            word(out, 0x0ff0000f); // fence rw,rw
        }
        Op::FMovRR => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let fmt = fp_fmt(inst.width);
            word(out, enc_r(0x10 | fmt, s, s, 0, d, OPC_FP_OP)); // fsgnj.s/d == fmv with rs2 == rs1
        }
        Op::FLoad => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: fload without a memory operand") };
            let (base, disp) = addr_expand(out, m);
            let f3 = if inst.width == Width::W32 { 2 } else { 3 };
            word(out, enc_i(disp, base, f3, d, OPC_FP_LOAD));
        }
        Op::FStore => {
            let s = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else { panic!("glcc native backend: fstore without a memory operand") };
            let (base, disp) = addr_expand(out, m);
            let f3 = if inst.width == Width::W32 { 2 } else { 3 };
            word(out, enc_s(disp, s, base, f3, OPC_FP_STORE));
        }
        Op::FAddRR | Op::FSubRR | Op::FMulRR | Op::FDivRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            // The operation lives in funct7[6:2]; funct3 is the
            // rounding mode (0 = RNE here).
            let f7op = match op_of(inst.op) {
                Op::FAddRR => 0x00,
                Op::FSubRR => 0x04,
                Op::FMulRR => 0x08,
                _ => 0x0c,
            };
            word(out, enc_r(f7op | fp_fmt(inst.width), b, a, 0, d, OPC_FP_OP));
        }
        Op::FNeg => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            // fsgnjn: funct7=0x10|fmt, funct3=1, rs2=rs1=s.
            word(out, enc_r(0x10 | fp_fmt(inst.width), s, s, 1, d, OPC_FP_OP));
        }
        Op::FSqrt => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_r(0x2c | fp_fmt(inst.width), 0, s, 0, d, OPC_FP_OP));
        }
        Op::FCmpGpr => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let which = ops_imm(inst, 3);
            let f3 = match which {
                0 => 2, // eq
                1 => 1, // lt
                _ => 0, // le
            };
            word(out, enc_r(0x50 | fp_fmt(inst.width), b, a, f3, d, OPC_FP_OP));
        }
        Op::FCvtSD => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_r(0x21, 0, s, 0, d, OPC_FP_OP)); // fcvt.d.s
        }
        Op::FCvtDS => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, enc_r(0x20, 1, s, 0, d, OPC_FP_OP)); // fcvt.s.d
        }
        Op::Scvtf | Op::Ucvtf => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let to_d = ops_imm(inst, 2) != 0;
            let fmt = if to_d { 1 } else { 0 };
            let int_ty = match (inst.width == Width::W64, matches!(op_of(inst.op), Op::Ucvtf)) {
                (false, false) => 0,
                (false, true) => 1,
                (true, false) => 2,
                (true, true) => 3,
            };
            word(out, enc_r(0x68 | fmt, int_ty, s, 0, d, OPC_FP_OP));
        }
        Op::Fcvtzs | Op::Fcvtzu => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let src_d = ops_imm(inst, 2) != 0;
            let fmt = if src_d { 1 } else { 0 };
            let int_ty = match (inst.width == Width::W64, matches!(op_of(inst.op), Op::Fcvtzu)) {
                (false, false) => 0,
                (false, true) => 1,
                (true, false) => 2,
                (true, true) => 3,
            };
            // Float-to-int conversions truncate toward zero (rm=1).
            word(out, enc_r(0x60 | fmt, int_ty, s, 1, d, OPC_FP_OP));
        }
        Op::GprToVec => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let fmt = fp_fmt(inst.width);
            word(out, enc_r(0x78 | fmt, 0, s, 0, d, OPC_FP_OP)); // fmv.s.x / fmv.d.x
        }
        Op::VecToGpr => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let fmt = fp_fmt(inst.width);
            word(out, enc_r(0x70 | fmt, 0, s, 0, d, OPC_FP_OP)); // fmv.x.s / fmv.x.d
        }
        Op::JmpTable => encode_jmp_table(inst, out),
        Op::MrsTp => {
            let d = ops_reg(inst, 0);
            word(out, enc_i(0, regs::TP as u32, 0, d, OPC_OP_IMM));
        }
        Op::Cas => encode_cas(inst, out),
    }
}

fn fp_fmt(width: Width) -> u32 {
    match width {
        Width::W32 => 0,
        Width::W64 => 1,
        _ => panic!("glcc native backend: riscv float width {width:?} not supported"),
    }
}

pub(super) fn br_funct3(pred: i64) -> (i64, bool) {
    // (funct3, swap-operands): beq=0 bne=1 blt=4 bge=5 bltu=6 bgeu=7.
    match pred {
        cond::PRED_EQ => (0, false),
        cond::PRED_NE => (1, false),
        cond::PRED_SLT => (4, false),
        cond::PRED_SLE => (5, true),
        cond::PRED_SGT => (4, true),
        cond::PRED_SGE => (5, false),
        cond::PRED_ULT => (6, false),
        cond::PRED_ULE => (7, true),
        cond::PRED_UGT => (6, true),
        cond::PRED_UGE => (7, false),
        _ => unreachable!("branch pred {pred}"),
    }
}

/// Branch-predicate inversion at the funct3 level (for completeness;
/// BrCond carries the full predicate instead).
#[allow(dead_code)]
pub(super) fn invert_funct3(f3: i64) -> i64 {
    match f3 {
        0 => 1,
        1 => 0,
        4 => 5,
        5 => 4,
        6 => 7,
        _ => 6,
    }
}

fn encode_jmp_table(inst: &MInst, out: &mut EncOut) {
    // Sequence (table follows immediately):
    //   auipc IP0, %pcrel_hi(table)      ; IP0 = table_base - 2^12ish... 
    // We instead load via a PC-relative offset fixed at encode time:
    // the table sits at a known byte distance from this instruction,
    // so auipc+addi with constant fields addresses it exactly.
    let index = ops_reg(inst, 0);
    let entries = inst.jump_table.as_ref().expect("JmpTable without table").entries.len();
    // Instructions before the table (10 words = 40 bytes) plus we
    // need table address = pc_of_auipc + TABLE_OFF.
    const TABLE_OFF: i64 = 28;
    // auipc IP0, hi(TABLE_OFF); addi IP0, IP0, lo(TABLE_OFF)
    let hi = ((TABLE_OFF + 0x800) >> 12) as u32;
    let lo = TABLE_OFF - ((hi as i64) << 12);
    word(out, enc_u(hi, regs::IP0 as u32, OPC_AUIPC));
    word(out, enc_i(lo, regs::IP0 as u32, 0, regs::IP0 as u32, OPC_OP_IMM));
    // slli IP1, index, 2 ; add IP1, IP0, IP1 ; lw IP1, 0(IP1)
    word(out, enc_r(0, 2, index, 1, regs::IP1 as u32, OPC_OP_IMM));
    word(out, enc_r(0, regs::IP1 as u32, regs::IP0 as u32, 0, regs::IP1 as u32, OPC_OP));
    word(out, enc_i(0, regs::IP1 as u32, 2, regs::IP1 as u32, OPC_LOAD)); // lw
    // add IP1, IP1, IP0 ; jalr zero, IP1, 0
    word(out, enc_r(0, regs::IP0 as u32, regs::IP1 as u32, 0, regs::IP1 as u32, OPC_OP));
    word(out, enc_i(0, regs::IP1 as u32, 0, 0, OPC_JALR));
    // Table: 32-bit offsets relative to the table base.
    out.table_base = Some(28);
    let jump_table = inst.jump_table.as_ref().expect("JmpTable without table");
    for (i, target) in jump_table.entries.iter().enumerate() {
        let _ = i;
        out.table_refs.push((28 + 4 * i as u32, *target));
    }
    for _ in 0..entries {
        word(out, 0);
    }
}

/// CAS retry loop:
///   0:  lr.w/d ip1, (base)
///   4:  bne ip1, expected, +20 -> done(24)
///   8:  sc.w/d ip0, replacement, (base)
///  12:  beq ip0, zero, +12 -> done(24)
///  16:  jal zero, -16 -> loop(0)
///  20:  jal zero, +4 -> done(24)
///  24:  mv old, ip1
fn encode_cas(inst: &MInst, out: &mut EncOut) {
    let (old, expected, replacement) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
    let Operand::Mem(m) = &inst.ops[3] else { panic!("glcc native backend: cas without a memory operand") };
    let base = match m.base {
        Some(Reg::P(p)) => p.hw as u32,
        other => panic!("glcc native backend: cas unresolved base {other:?}"),
    };
    debug_assert!(m.index.is_none() && m.disp == 0, "cas mem must be a plain base");
    let w = is_w32(inst.width);
    let f3 = if w { 2 } else { 3 };
    let ip0 = regs::IP0 as u32;
    let ip1 = regs::IP1 as u32;
    word(out, enc_r(0x08, 0, base, f3, ip1, 0x2f)); // lr.w/d ip1, (base)
    word(out, enc_b(20, expected, ip1, 1, OPC_BR)); // bne ip1, expected, done
    word(out, enc_r(0x0c, replacement, base, f3, ip0, 0x2f)); // sc.w/d
    word(out, enc_b(12, 0, ip0, 0, OPC_BR)); // beq ip0, zero, done
    word(out, enc_j(-16, 0, OPC_JAL)); // j loop
    word(out, enc_j(4, 0, OPC_JAL)); // j done
    word(out, enc_i(0, ip1, 0, old, OPC_OP_IMM)); // mv old, ip1
}

fn spill_mem(f: &MFunction, slot: u32) -> MemOperand {
    let index = f.frame.spill_start as usize + slot as usize;
    MemOperand {
        base: Some(Reg::P(crate::machine::PReg::gpr(regs::FP))),
        index: None,
        scale: 0,
        disp: -(f.frame.slots[index].offset as i64),
        sym: None,
    }
}

fn spill_load_store(f: &MFunction, inst: &MInst, out: &mut EncOut, slot: u32, hw: u32, is_store: bool, vec: bool) {
    // Vec-class spills own a two-slot (16-byte) pair; the low half
    // (slot + 1) holds the scalar value.
    let slot = if vec { slot + 1 } else { slot };
    let m = spill_mem(f, slot);
    let (base, disp) = addr_expand(out, &m);
    if vec {
        let f3 = if inst.width == Width::W32 { 2 } else { 3 };
        if is_store {
            word(out, enc_s(disp, hw, base, f3, OPC_FP_STORE));
        } else {
            word(out, enc_i(disp, base, f3, hw, OPC_FP_LOAD));
        }
    } else if is_store {
        word(out, enc_s(disp, hw, base, store_funct3(inst.width), OPC_STORE));
    } else {
        word(out, enc_i(disp, base, load_funct3(inst.width, false), hw, OPC_LOAD));
    }
}

fn move_encoded(f: &MFunction, inst: &MInst, out: &mut EncOut) {
    match (&inst.ops[0], &inst.ops[1]) {
        (Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(s))) => {
            if d == s {
                return;
            }
            if d.class == crate::machine::RegClass::Vec {
                let fmt = fp_fmt(inst.width);
                word(out, enc_r(0x10 | fmt, s.hw as u32, s.hw as u32, 0, d.hw as u32, OPC_FP_OP));
            } else {
                word(out, enc_i(0, s.hw as u32, 0, d.hw as u32, OPC_OP_IMM));
            }
        }
        (Operand::Reg(Reg::P(d)), Operand::Reg(Reg::Spill(slot))) => {
            spill_load_store(f, inst, out, *slot, d.hw as u32, false, d.class == crate::machine::RegClass::Vec)
        }
        (Operand::Reg(Reg::Spill(slot)), Operand::Reg(Reg::P(s))) => {
            spill_load_store(f, inst, out, *slot, s.hw as u32, true, s.class == crate::machine::RegClass::Vec)
        }
        other => panic!("glcc native backend: riscv MOVE shape {other:?}"),
    }
}
