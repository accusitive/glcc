//! PowerPC64 instruction encoding. All instructions are fixed 32-bit
//! big-endian words; sequences that need scratch registers use r0/r11
//! (r12 only for indirect calls). Constants and encodings were checked
//! against clang's integrated assembler for `powerpc64-linux-gnu`.

use crate::isa::{EncOut, RelocReq};
use crate::machine::{MFunction, MInst, Operand, PReg, Reg, RelocKind, Width};

use super::Flavor;
use super::regs;
use super::tables::{Op, op_of};

pub fn encode(f: &MFunction, inst: &MInst, out: &mut EncOut, flavor: Flavor) {
    let ps3 = flavor == Flavor::Ps3;
    let xenon = flavor == Flavor::Xenon;
    if inst.op.is_pseudo() {
        return match inst.op {
            crate::machine::OpId::MOVE => move_encoded(f, inst, out),
            crate::machine::OpId::NOP => {}
            crate::machine::OpId::RET => word(out, 0x4E80_0020),         // blr
            crate::machine::OpId::UNREACHABLE => word(out, 0x7FE0_0008), // trap
            #[cfg(not(feature = "inline-asm"))]
            crate::machine::OpId::ASM => {
                panic!("glcc native backend: inline asm is disabled in this build (glcc_codegen `inline-asm` feature)");
            }
            #[cfg(feature = "inline-asm")]
            crate::machine::OpId::ASM => {
                // Render the template with the registers the
                // allocator chose and splice the glasm-assembled
                // bytes in. The selection-time probe validated this
                // shape, so an error here is a render bug, not a
                // user error.
                let blob = inst.asm.as_ref().expect("ASM inst without a blob");
                fn preg_of(blob: &crate::machine::AsmBlob, inst: &MInst, i: usize) -> PReg {
                    if let Some(target) = blob.slots[i].rides {
                        return preg_of(blob, inst, target);
                    }
                    let mut cursor = 0usize;
                    for (j, slot) in blob.slots.iter().enumerate() {
                        if j == i {
                            break;
                        }
                        cursor += blob.ops_of(slot);
                    }
                    // A read-modify-write pair renders the output side.
                    let last = cursor + blob.ops_of(&blob.slots[i]) - 1;
                    match &inst.ops[last] {
                        Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => *p,
                        other => panic!("glcc native backend: asm operand {other:?} was not allocated"),
                    }
                }
                let (bytes, relocs, sides, text_symbols) = crate::asm::blob_ppc64(
                    &blob.template,
                    &blob.slots,
                    &blob.labels,
                    blob.is_basic,
                    blob.is_goto,
                    blob.unique,
                    &|i: usize| preg_of(blob, inst, i),
                    match flavor {
                        Flavor::Linux => glasm::Arch::Ppc64,
                        Flavor::Ps3 => glasm::Arch::Ppc64Ps3,
                        Flavor::Xenon => glasm::Arch::Ppc64Xenon,
                    },
                )
                .unwrap_or_else(|reason| panic!("glcc native backend: inline asm encoding failed: {reason}"));
                out.bytes.extend_from_slice(&bytes);
                // The probe at selection time used stand-in registers,
                // whose identities do not change PPC64 encodings, but
                // re-pair offsets with symbols resolved at selection
                // time all the same (the fresh offsets are authoritative).
                assert_eq!(relocs.len(), blob.sym_relocs.len());
                for (rel, (resolved, symop)) in relocs.iter().zip(&blob.sym_relocs) {
                    out.relocs.push(RelocReq {
                        at: rel.offset,
                        size: rel.size,
                        pcrel: rel.pcrel,
                        addend: rel.addend,
                        local: resolved.local.clone(),
                        sym: symop.clone(),
                    });
                }
                assert_eq!(sides.len(), blob.side_sections.len());
                out.sides = sides
                    .into_iter()
                    .zip(blob.side_sections.iter())
                    .map(|(side, resolved)| {
                        assert_eq!(side.relocs.len(), resolved.relocs.len());
                        crate::machine::AsmSideSection {
                            name: side.name,
                            write: side.write,
                            exec: side.exec,
                            nobits: side.nobits,
                            data: side.data,
                            relocs: side
                                .relocs
                                .into_iter()
                                .zip(resolved.relocs.iter())
                                .map(|(rel, (resolved, symop))| {
                                    (
                                        crate::machine::AsmSymReloc {
                                            offset: rel.offset,
                                            size: rel.size,
                                            pcrel: rel.pcrel,
                                            addend: rel.addend,
                                            local: resolved.local.clone(),
                                            sym: resolved.sym.clone(),
                                        },
                                        symop.clone(),
                                    )
                                })
                                .collect(),
                            symbols: side
                                .symbols
                                .into_iter()
                                .map(|sym| crate::machine::AsmSideSymbol {
                                    name: sym.name,
                                    value: sym.value,
                                    global: sym.global,
                                    weak: sym.weak,
                                })
                                .collect(),
                        }
                    })
                    .collect();
                out.text_symbols = text_symbols
                    .into_iter()
                    .map(|sym| crate::machine::AsmSideSymbol {
                        name: sym.name,
                        value: sym.value,
                        global: sym.global,
                        weak: sym.weak,
                    })
                    .collect();
            }
            crate::machine::OpId::JMP => {
                word(out, 0x4800_0000); // b
                out.block_refs.push((0, inst.branch.as_ref().expect("JMP branch").targets[0]));
            }
            other => panic!("glcc native backend: cannot encode pseudo op {other:?}"),
        };
    }

    match op_of(inst.op) {
        Op::MovRR => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            mr(out, d, s);
        }
        Op::Const64 => {
            let d = ops_reg(inst, 0);
            let v = ops_imm(inst, 1) as u64;
            const64(v, d, out);
        }
        Op::Lea => {
            let d = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else {
                panic!("glcc native backend: lea without a memory operand")
            };
            if let Some(sym) = &m.sym {
                // lis dst, sym+A@ha; addi dst, dst, sym+A@l. The
                // relocation fields are the low halfwords of the
                // big-endian instruction words.
                word(out, 0x3C00_0000 | (d as u32) << 21);
                word(out, 0x3800_0000 | (d as u32) << 21 | (d as u32) << 16);
                let mut hi = sym.clone();
                hi.reloc = RelocKind::PpcAddrHi;
                out.relocs.push(RelocReq {
                    at: 2,
                    size: 2,
                    pcrel: false,
                    addend: m.disp,
                    local: None,
                    sym: hi,
                });
                let mut lo = sym.clone();
                lo.reloc = RelocKind::PpcAddrLo;
                out.relocs.push(RelocReq {
                    at: 6,
                    size: 2,
                    pcrel: false,
                    addend: m.disp,
                    local: None,
                    sym: lo,
                });
                return;
            }
            let base = match m.base {
                Some(Reg::P(p)) => p.hw,
                Some(other) => panic!("glcc native backend: unresolved lea base {other:?}"),
                None => panic!("glcc native backend: lea without base or symbol"),
            };
            match m.index {
                Some(Reg::P(p)) => {
                    if m.scale > 0 {
                        shl_i(out, regs::SCRATCH, p.hw, m.scale as u32);
                    } else {
                        mr(out, regs::SCRATCH, p.hw);
                    }
                    add_rr(out, d, base, regs::SCRATCH);
                }
                Some(other) => panic!("glcc native backend: unresolved lea index {other:?}"),
                None => {
                    if d != base {
                        mr(out, d, base);
                    }
                }
            }
            if m.disp != 0 {
                add_imm(out, d, d, m.disp);
            }
        }
        Op::Load | Op::FLoad => {
            let rt = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else {
                panic!("glcc native backend: load without a memory operand")
            };
            let float = op_of(inst.op) == Op::FLoad;
            load_store(out, rt, m, inst.width, float, false);
        }
        Op::Store | Op::FStore => {
            let rt = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else {
                panic!("glcc native backend: store without a memory operand")
            };
            let float = op_of(inst.op) == Op::FStore;
            load_store(out, rt, m, inst.width, float, true);
        }
        Op::AddRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            add_rr(out, d, a, b);
        }
        Op::SubRR => {
            // subf dst, b, a computes a - b.
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0050 | (d as u32) << 21 | (b as u32) << 16 | (a as u32) << 11);
        }
        Op::AndRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0038 | (a as u32) << 21 | (d as u32) << 16 | (b as u32) << 11);
        }
        Op::OrRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            or_rr(out, d, a, b);
        }
        Op::EorRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0278 | (a as u32) << 21 | (d as u32) << 16 | (b as u32) << 11);
        }
        Op::MulRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let base = if inst.width == Width::W32 { 0x7C00_01D6 } else { 0x7C00_01D2 };
            word(out, base | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::MulhU => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0012 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::MulhS => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0092 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
        }
        // Xenon hardware division (encodings verified against XDK
        // `cl.exe` output, including its trap sequences).
        Op::DivW | Op::DivWu | Op::DivD | Op::DivDu => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let low: u32 = match op_of(inst.op) {
                Op::DivW => 982,
                Op::DivWu => 918,
                Op::DivD => 978,
                _ => 914,
            };
            word(out, 0x7C00_0000 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11 | low);
        }
        Op::AndcRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x7C00_0078 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::RotlI32 => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            word(out, 0x5400_0000 | (a as u32) << 21 | (d as u32) << 16 | n << 11 | 0x3E);
        }
        Op::RotlI64 => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            word(out, 0x7800_0000 | (a as u32) << 21 | (d as u32) << 16 | n << 11);
        }
        Op::TrapLeZ => {
            let a = ops_reg(inst, 0);
            let base = if inst.width == Width::W32 { 0x0CC0_0000 } else { 0x08C0_0000 };
            word(out, base | (a as u32) << 16);
        }
        Op::TrapGeM1 => {
            let a = ops_reg(inst, 0);
            let base = if inst.width == Width::W32 { 0x0CA0_0000 } else { 0x08A0_0000 };
            word(out, base | (a as u32) << 16 | 0xFFFF);
        }
        Op::AddI => {
            let (d, a, imm) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2));
            add_imm(out, d, a, imm);
        }
        Op::SubI => {
            let (d, a, imm) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2));
            sub_imm(out, d, a, imm);
        }
        Op::MulI => {
            let (d, a, imm) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2));
            if inst.width == Width::W64 && (-32768..=32767).contains(&imm) {
                word(out, 0x1C00_0000 | (d as u32) << 21 | (a as u32) << 16 | (imm as u32 & 0xFFFF));
                return;
            }
            const64(imm as u64, regs::SCRATCH, out);
            let base = if inst.width == Width::W32 { 0x7C00_01D6 } else { 0x7C00_01D2 };
            word(out, base | (d as u32) << 21 | (a as u32) << 16 | (regs::SCRATCH as u32) << 11);
        }
        Op::Neg => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0x7C00_00D0 | (d as u32) << 21 | (a as u32) << 16);
        }
        Op::Not => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0x7C00_00F8 | (a as u32) << 21 | (d as u32) << 16 | (a as u32) << 11);
        }
        Op::Cntlzd => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0x7C00_0074 | (a as u32) << 21 | (d as u32) << 16);
        }
        Op::Popcntb => {
            let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0x7C00_00F4 | (a as u32) << 21 | (d as u32) << 16);
        }
        // X-form shifts take the value in RS and the destination in RA.
        Op::ShlRR => shift_rr(inst, out, 0x7C00_0036),
        Op::LshrRR => shift_rr(inst, out, 0x7C00_0436),
        Op::AshrRR => shift_rr(inst, out, 0x7C00_0634),
        Op::ShlI => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            shl_i(out, d, a, n);
        }
        Op::LshrI => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            shr_i(out, d, a, n);
        }
        Op::AsrI => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            asr_i(out, d, a, n);
        }
        Op::Cmp | Op::Cmpl => {
            let (a, b) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let wide = inst.width == Width::W64;
            let base = match (op_of(inst.op) == Op::Cmpl, wide) {
                (false, false) => 0x7C00_0000,
                (false, true) => 0x7C20_0000,
                (true, false) => 0x7C00_0040,
                (true, true) => 0x7C20_0040,
            };
            word(out, base | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::CmpI | Op::CmplI => {
            let (a, imm) = (ops_reg(inst, 0), ops_imm(inst, 1));
            let wide = inst.width == Width::W64;
            let base = match (op_of(inst.op) == Op::CmplI, wide) {
                (false, false) => 0x2C00_0000,
                (false, true) => 0x2C20_0000,
                (true, false) => 0x2800_0000,
                (true, true) => 0x2820_0000,
            };
            word(out, base | (a as u32) << 16 | (imm as u32 & 0xFFFF));
        }
        Op::Tst => {
            let a = ops_reg(inst, 0);
            word(out, 0x2800_0000 | (a as u32) << 16);
        }
        Op::Cset => {
            let (d, bit) = (ops_reg(inst, 0), ops_imm(inst, 1) as u32);
            mfcr(out, regs::R0);
            // mfcr leaves CR0 in the high word: LT is bit 31 and each
            // following condition bit is one lower, so rotate by bit+1
            // to bring it to the mask's low bit.
            let rot = (bit + 1) & 31;
            rlwinm(out, d, regs::R0, rot, 31, 31);
        }
        Op::Sel => {
            let (d, then, els, bit) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2), ops_imm(inst, 3) as u32);
            mfcr(out, regs::R0);
            let rot = (bit + 1) & 31;
            rlwinm(out, regs::R0, regs::R0, rot, 31, 31);
            // r0 = 0 or all-ones mask.
            word(out, 0x7C00_00D0); // neg r0, r0
            // Keep both halves out of `d`'s register: d may alias a
            // dying input, and the second half must still read `els`.
            word(out, 0x7C00_0038 | (then as u32) << 21 | (regs::SCRATCH as u32) << 16); // r11 = then & mask
            word(out, 0x7C00_0078 | (els as u32) << 21 | (regs::CALL_SCRATCH as u32) << 16); // r12 = els & ~mask
            or_rr(out, d, regs::SCRATCH, regs::CALL_SCRATCH);
        }
        Op::Cror | Op::Crand | Op::Crnor => {
            let (bt, ba, bb) = (ops_imm(inst, 0) as u32, ops_imm(inst, 1) as u32, ops_imm(inst, 2) as u32);
            let base = match op_of(inst.op) {
                Op::Cror => 0x4C00_0382,
                Op::Crand => 0x4C00_0202,
                _ => 0x4C00_0042,
            };
            word(out, base | bt << 21 | ba << 16 | bb << 11);
        }
        Op::Sxtb => unary(inst, out, 0x7C00_0774),
        Op::Sxth => unary(inst, out, 0x7C00_0734),
        Op::Sxtw => unary(inst, out, 0x7C00_07B4),
        Op::Zrldi => {
            let (d, a, n) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            word(out, 0x7800_0000 | (a as u32) << 21 | (d as u32) << 16 | mb_field(n));
        }
        Op::BCond => {
            let bit = ops_imm(inst, 0) as u32;
            let targets = &inst.branch.as_ref().expect("bcond branch").targets;
            // Keep every patched field an unconditional `b`: `bc` has
            // BO/BI inside the 24-bit displacement field, so it cannot
            // share the LI patcher. Branch past the two `b`s when the
            // condition is false.
            word(out, 0x4000_0000 | 4 << 21 | bit << 16 | 8);
            word(out, 0x4800_0000);
            out.block_refs.push((4, targets[0]));
            word(out, 0x4800_0000);
            out.block_refs.push((8, if targets.len() > 1 { targets[1] } else { targets[0] }));
        }
        Op::Bl => {
            let sym = match inst.ops.iter().find_map(|o| match o {
                Operand::Sym(s) => Some(s.clone()),
                _ => None,
            }) {
                Some(s) => s,
                None => panic!("glcc native backend: bl without a symbol"),
            };
            if xenon {
                // MSVC Xenon: a plain `bl` to the code address; there
                // is no TOC to save (r2 is not a TOC pointer there).
                word(out, 0x4800_0001);
                let mut s = sym;
                s.reloc = RelocKind::Plt32;
                out.relocs.push(RelocReq {
                    at: 0,
                    size: 4,
                    pcrel: true,
                    addend: 0,
                    local: None,
                    sym: s,
                });
                return;
            }
            // ELFv1 TOC discipline: save our TOC in the outgoing
            // header's TOC slot (callerSP+40) and restore it after
            // the call. A PRX stub tail-jumps to the module function
            // with the module's TOC in r2 and does not restore ours;
            // Sony-compiled callers reload r2 from 40(r1) after every
            // such call. Doing this at encode time keeps the pair
            // welded to the branch (the scheduler must not move
            // physical-register memory ops across calls). Every
            // call site adjusts SP by an outgoing area first, so
            // the header slot at SP+40 is free scratch.
            word(out, 0xF841_0028); // std r2, 40(r1)
            word(out, 0x4800_0001);
            let mut s = sym;
            s.reloc = RelocKind::Plt32;
            out.relocs.push(RelocReq {
                at: 4,
                size: 4,
                pcrel: true,
                addend: 0,
                local: None,
                sym: s,
            });
            word(out, 0xE841_0028); // ld r2, 40(r1)
        }
        Op::Blr => {
            // ELFv1 descriptor: [code, TOC, environment]. r11 is the
            // environment register on entry to the callee.
            let callee = inst
                .ops
                .iter()
                .find_map(|o| match o {
                    Operand::Reg(Reg::P(p)) => Some(p.hw),
                    _ => None,
                })
                .expect("blr without a register callee");
            if xenon {
                // MSVC Xenon function pointers are plain code
                // addresses: mtctr the pinned register and bctrl.
                word(out, 0x7C09_03A6 | ((callee as u32) << 21)); // mtctr callee
                word(out, 0x4E80_0421); // bctrl
                return;
            }
            word(out, 0xF841_0028); // std r2, 40(r1) (TOC save, see Bl)
            mr(out, regs::SCRATCH, callee);
            if ps3 {
                // Two-word descriptor {code, toc}: load the 32-bit
                // code word and branch through CTR, leaving r2 — the
                // single module TOC set up by the PS3 startup code —
                // untouched.
                load_disp(out, 0x8000_0000, regs::R12, regs::SCRATCH, 0); // lwz r12,0(r11)
                word(out, 0x7C09_03A6 | ((regs::R12 as u32) << 21)); // mtctr r12
            } else {
                load_disp(out, 0xE800_0000, callee, regs::SCRATCH, 0); // ld r12,0(r11)
                load_disp(out, 0xE800_0000, regs::TOC, regs::SCRATCH, 8); // ld r2,8(r11)
                load_disp(out, 0xE800_0000, regs::SCRATCH, regs::SCRATCH, 16); // ld r11,16(r11)
                word(out, 0x7C09_03A6 | (callee as u32) << 21); // mtctr
            }
            word(out, 0x4E80_0421); // bctrl
            word(out, 0xE841_0028); // ld r2, 40(r1)
        }
        Op::Sync => word(out, 0x7C00_04AC),
        Op::FMovRR => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0xFC00_0090 | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::FAddRR => float3(inst, out, 0xFC00_002A, 0xEC00_002A),
        Op::FSubRR => float3(inst, out, 0xFC00_0028, 0xEC00_0028),
        // Multiply is A-form: the second source is in the FRB field at
        // bits 6..10 (FRC, zero, sits at 11..15).
        Op::FMulRR => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let base = if inst.width == Width::W32 { 0xEC00_0032 } else { 0xFC00_0032 };
            word(out, base | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 6);
        }
        Op::FDivRR => float3(inst, out, 0xFC00_0024, 0xEC00_0024),
        Op::FNeg => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0xFC00_0050 | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::FSqrt => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let base = if inst.width == Width::W32 { 0xEC00_002C } else { 0xFC00_002C };
            word(out, base | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::FCmp => {
            let (a, b) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0xFC00_0000 | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::Frsp => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            word(out, 0xFC00_0018 | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::Scvtf | Op::Ucvtf => {
            let (d, s, bits) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2) as u32);
            let unsigned = op_of(inst.op) == Op::Ucvtf;
            if unsigned && bits == 64 {
                // `fcfid` is signed-only. Values below 2^63 convert
                // directly; above it use the (x>>1)|(x&1) trick and
                // double the result. A fixed-length branch keeps the
                // encoder self-contained.
                let start = out.bytes.len();
                // cmpdi cr0,s,0
                word(out, 0x2C20_0000 | (s as u32) << 16);
                let bc_at = out.bytes.len();
                word(out, 0x4080_0000); // bge direct (patched below)
                word(out, 0x7C00_0436 | (s as u32) << 21 | (regs::R0 as u32) << 16 | 1 << 11); // srdi r0,s,1
                word(out, 0x7800_0000 | (s as u32) << 21 | (regs::SCRATCH as u32) << 16 | mb_field(63)); // clrldi r11,s,63
                or_rr(out, regs::R0, regs::R0, regs::SCRATCH);
                let addr = scratch_addr(f, out, flavor);
                store_disp(out, 0xF800_0000, regs::R0, addr, 0);
                load_disp(out, 0xC800_0000, 0, addr, 0); // lfd f0
                word(out, 0xFC00_069C | (d as u32) << 21); // fcfid d,f0
                word(out, 0xFC00_002A | (d as u32) << 21 | (d as u32) << 16 | (d as u32) << 11); // fadd d,d,d
                let b_at = out.bytes.len();
                word(out, 0x4800_0000); // b done
                let direct = out.bytes.len();
                let addr = scratch_addr(f, out, flavor);
                store_disp(out, 0xF800_0000, s, addr, 0);
                load_disp(out, 0xC800_0000, 0, addr, 0);
                word(out, 0xFC00_069C | (d as u32) << 21);
                let done = out.bytes.len();
                patch_disp(out, bc_at, (direct - bc_at) as i64);
                patch_disp(out, b_at, (done - b_at) as i64);
                let _ = start;
            } else {
                if unsigned && bits < 64 {
                    // Zero-extend into r0.
                    let n = 64 - bits;
                    word(out, 0x7800_0000 | (s as u32) << 21 | (regs::R0 as u32) << 16 | mb_field(n));
                } else if bits < 64 {
                    sign_extend(out, regs::R0, s, bits);
                } else {
                    mr(out, regs::R0, s);
                }
                let addr = scratch_addr(f, out, flavor);
                store_disp(out, 0xF800_0000, regs::R0, addr, 0); // std r0
                load_disp(out, 0xC800_0000, 0, addr, 0); // lfd f0
                word(out, 0xFC00_069C | (d as u32) << 21); // fcfid d, f0
            }
            if inst.width == Width::W32 {
                word(out, 0xFC00_0018 | (d as u32) << 21 | (d as u32) << 11); // frsp d,d
            }
        }
        Op::Fcvtzs | Op::Fcvtzus => {
            let (d, s, _bits) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_imm(inst, 2));
            let unsigned = op_of(inst.op) == Op::Fcvtzus;
            let addr = scratch_addr(f, out, flavor);
            if inst.width == Width::W32 {
                let base = if unsigned { 0xFC00_011E } else { 0xFC00_001E }; // fctiwuz/fctiwz
                word(out, base | (s as u32) << 11); // f0 = int
                word(out, 0x7C00_07AE | (addr as u32) << 11); // stfiwx f0,0,r11
                load_disp(out, 0x8000_0000, d, addr, 0); // lwz d,0(r11)
            } else {
                let base = if unsigned { 0xFC00_075E } else { 0xFC00_065E }; // fctiduz/fctidz
                word(out, base | (s as u32) << 11);
                store_disp(out, 0xD800_0000, 0, addr, 0); // stfd f0,0(r11)
                load_disp(out, 0xE800_0000, d, addr, 0); // ld d,0(r11)
            }
        }
        Op::GprToVec => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let addr = scratch_addr(f, out, flavor);
            if inst.width == Width::W32 {
                store_disp(out, 0x9000_0000, s, addr, 0); // stw
                load_disp(out, 0xC000_0000, d, addr, 0); // lfs
            } else {
                store_disp(out, 0xF800_0000, s, addr, 0); // std
                load_disp(out, 0xC800_0000, d, addr, 0); // lfd
            }
        }
        Op::VecToGpr => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let addr = scratch_addr(f, out, flavor);
            if inst.width == Width::W32 {
                store_disp(out, 0xD000_0000, s, addr, 0); // stfs
                load_disp(out, 0x8000_0000, d, addr, 0); // lwz
            } else {
                store_disp(out, 0xD800_0000, s, addr, 0); // stfd
                load_disp(out, 0xE800_0000, d, addr, 0); // ld
            }
        }
        Op::Mfcr => {
            let d = ops_reg(inst, 0);
            mfcr(out, d);
        }
        Op::MfLr => {
            let d = ops_reg(inst, 0);
            word(out, 0x7C08_02A6 | (d as u32) << 21);
        }
        Op::MtLr => {
            let s = ops_reg(inst, 0);
            word(out, 0x7C08_03A6 | (s as u32) << 21);
        }
        Op::VLoad | Op::VStore => {
            let rt = ops_reg(inst, 0);
            let Operand::Mem(m) = &inst.ops[1] else {
                panic!("glcc native backend: vmx load/store without a memory operand")
            };
            vmx_load_store(out, rt, m, op_of(inst.op) == Op::VStore);
        }
        Op::VMovRR => {
            // `vor`: also the vector-or op (selection emits it with
            // two distinct sources; moves repeat one source).
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x1000_0484 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
        }
        Op::VAddI | Op::VSubI => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let base = match (op_of(inst.op), inst.width) {
                (Op::VAddI, Width::W8) => 0x1000_0000,
                (Op::VAddI, Width::W16) => 0x1000_0040,
                (Op::VAddI, Width::W32) => 0x1000_0080,
                (Op::VSubI, Width::W8) => 0x1000_0400,
                (Op::VSubI, Width::W16) => 0x1000_0440,
                (Op::VSubI, Width::W32) => 0x1000_0480,
                (op, w) => panic!("glcc native backend: vector add/sub {op:?} at width {w:?}"),
            };
            vx3(out, base, d, a, b);
        }
        Op::VFAdd => vx3m(inst, out, 0x1000_000A),
        Op::VFSub => vx3m(inst, out, 0x1000_004A),
        Op::VFMul => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            word(out, 0x1000_04C4); // vxor v0, v0, v0 (scratch zero)
            // vmaddfp vd, va, vb, v0: addend field (bits 11-15) is v0.
            word(out, 0x1000_002E | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 6);
        }
        Op::VAnd => vx3m(inst, out, 0x1000_0404),
        Op::VAndc => vx3m(inst, out, 0x1000_0444),
        Op::VXor => vx3m(inst, out, 0x1000_04C4),
        Op::VNor => vx3m(inst, out, 0x1000_0504),
        Op::VCmpGtU | Op::VCmpGtS | Op::VCmpEq => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let base = match (op_of(inst.op), inst.width) {
                (Op::VCmpGtU, Width::W8) => 0x1000_0206,
                (Op::VCmpGtU, Width::W16) => 0x1000_0246,
                (Op::VCmpGtU, Width::W32) => 0x1000_0286,
                (Op::VCmpGtS, Width::W8) => 0x1000_0306,
                (Op::VCmpGtS, Width::W16) => 0x1000_0346,
                (Op::VCmpGtS, Width::W32) => 0x1000_0386,
                (Op::VCmpEq, Width::W8) => 0x1000_0006,
                (Op::VCmpEq, Width::W16) => 0x1000_0046,
                (Op::VCmpEq, Width::W32) => 0x1000_0086,
                (op, w) => panic!("glcc native backend: vector compare {op:?} at width {w:?}"),
            };
            vx3(out, base, d, a, b);
        }
        Op::VCmpGtF => vx3m(inst, out, 0x1000_02C6),
        Op::VCmpEqF => vx3m(inst, out, 0x1000_00C6),
        Op::VSplat => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let base = match inst.width {
                Width::W8 => 0x1000_020C,
                Width::W16 => 0x1001_024C,
                Width::W32 => 0x1002_028C,
                w => panic!("glcc native backend: vsplat at width {w:?}"),
            };
            word(out, base | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::VSplatI => {
            let d = ops_reg(inst, 0);
            let imm = ops_imm(inst, 1) as u32 & 31;
            let base = match inst.width {
                Width::W8 => 0x1000_030C,
                Width::W16 => 0x1000_034C,
                Width::W32 => 0x1000_038C,
                w => panic!("glcc native backend: vspltis at width {w:?}"),
            };
            word(out, base | (d as u32) << 21 | imm << 16);
        }
        Op::VSel | Op::VPerm => {
            let (d, a, b, c) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2), ops_reg(inst, 3));
            let base = if op_of(inst.op) == Op::VSel { 0x1000_002A } else { 0x1000_002B };
            word(out, base | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11 | (c as u32) << 6);
        }
        Op::VShl | Op::VSrl | Op::VSra => {
            let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
            let base = match (op_of(inst.op), inst.width) {
                (Op::VShl, Width::W8) => 0x1000_0104,
                (Op::VShl, Width::W16) => 0x1000_0144,
                (Op::VShl, Width::W32) => 0x1000_0184,
                (Op::VSrl, Width::W8) => 0x1000_0204,
                (Op::VSrl, Width::W16) => 0x1000_0244,
                (Op::VSrl, Width::W32) => 0x1000_0284,
                (Op::VSra, Width::W8) => 0x1000_0304,
                (Op::VSra, Width::W16) => 0x1000_0344,
                (Op::VSra, Width::W32) => 0x1000_0384,
                (op, w) => panic!("glcc native backend: vector shift {op:?} at width {w:?}"),
            };
            vx3(out, base, d, a, b);
        }
        Op::VLvsl | Op::VLvsr => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let base = if op_of(inst.op) == Op::VLvsl { 0x7C00_000C } else { 0x7C00_004C };
            word(out, base | (d as u32) << 21 | (s as u32) << 11);
        }
        Op::Bswap => {
            let (d, s) = (ops_reg(inst, 0), ops_reg(inst, 1));
            let addr = scratch_addr(f, out, flavor);
            match inst.width {
                Width::W64 => {
                    store_disp(out, 0xF800_0000, s, addr, 0); // std s,0(r11)
                    word(out, 0x7C00_042C | (regs::R0 as u32) << 21 | (addr as u32) << 11); // lwbrx r0,0,r11
                    add_imm(out, regs::SCRATCH, regs::SCRATCH, 4);
                    word(out, 0x7C00_042C | (regs::R12 as u32) << 21 | (regs::SCRATCH as u32) << 11); // lwbrx r12,0,r11
                    // High half is the reversed low word.
                    shl_i(out, regs::R12, regs::R12, 32);
                    or_rr(out, d, regs::R0, regs::R12);
                }
                Width::W32 => {
                    store_disp(out, 0x9000_0000, s, addr, 0);
                    word(out, 0x7C00_042C | (d as u32) << 21 | (addr as u32) << 11);
                }
                w => panic!("glcc native backend: bswap at width {w:?} is not supported"),
            }
        }
    }
}

fn word(out: &mut EncOut, w: u32) {
    out.bytes.extend_from_slice(&w.to_be_bytes());
}

/// Patch an encoder-internal branch field at `at` (an absolute offset
/// within the current instruction's bytes) to a byte displacement.
fn patch_disp(out: &mut EncOut, at: usize, disp: i64) {
    let mut w = u32::from_be_bytes(out.bytes[at..at + 4].try_into().unwrap());
    w = (w & !0x03FF_FFFC) | (disp as u32 & 0x03FF_FFFC);
    out.bytes[at..at + 4].copy_from_slice(&w.to_be_bytes());
}

fn ops_reg(inst: &MInst, slot: usize) -> u8 {
    match &inst.ops[slot] {
        Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => p.hw,
        other => panic!("glcc native backend: register slot has {other:?} at encode time"),
    }
}

fn ops_imm(inst: &MInst, slot: usize) -> i64 {
    match &inst.ops[slot] {
        Operand::Imm(i) => *i,
        other => panic!("glcc native backend: immediate slot has {other:?} at encode time"),
    }
}

fn mr(out: &mut EncOut, d: u8, s: u8) {
    word(out, 0x7C00_0378 | (s as u32) << 21 | (d as u32) << 16 | (s as u32) << 11);
}

fn or_rr(out: &mut EncOut, d: u8, a: u8, b: u8) {
    word(out, 0x7C00_0378 | (a as u32) << 21 | (d as u32) << 16 | (b as u32) << 11);
}

fn add_rr(out: &mut EncOut, d: u8, a: u8, b: u8) {
    word(out, 0x7C00_0214 | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
}

/// X-form shift: `sld RA,RS,RB` (value in RS, destination in RA).
fn shift_rr(inst: &MInst, out: &mut EncOut, base: u32) {
    let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
    word(out, base | (a as u32) << 21 | (d as u32) << 16 | (b as u32) << 11);
}

fn unary(inst: &MInst, out: &mut EncOut, base: u32) {
    let (d, a) = (ops_reg(inst, 0), ops_reg(inst, 1));
    word(out, base | (a as u32) << 21 | (d as u32) << 16);
}

fn float3(inst: &MInst, out: &mut EncOut, double: u32, single: u32) {
    let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
    let base = if inst.width == Width::W32 { single } else { double };
    word(out, base | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
}

fn mfcr(out: &mut EncOut, d: u8) {
    word(out, 0x7C00_0026 | (d as u32) << 21);
}

fn rlwinm(out: &mut EncOut, a: u8, s: u8, sh: u32, mb: u32, me: u32) {
    word(out, 0x5400_0000 | (s as u32) << 21 | (a as u32) << 16 | sh << 11 | mb << 6 | me << 1);
}

/// The split MB/ME field of the RLD instructions.
fn mb_field(v: u32) -> u32 {
    (v & 0x20) | ((v & 0x1F) << 6)
}

fn shl_i(out: &mut EncOut, d: u8, a: u8, n: u32) {
    // sldi d,a,n = rldicr d,a,n,63-n
    let me = 63 - n;
    word(
        out,
        0x7800_0000 | (a as u32) << 21 | (d as u32) << 16 | (n & 0x1F) << 11 | (((n >> 5) & 1) << 1) | mb_field(me) | 0x4,
    );
}

fn shr_i(out: &mut EncOut, d: u8, a: u8, n: u32) {
    // srdi d,a,n = rldicl d,a,64-n,n (rotate left by 64-n keeps the
    // bits a right shift drops into the mask window).
    let sh = (64 - n) % 64;
    word(
        out,
        0x7800_0000 | (a as u32) << 21 | (d as u32) << 16 | (sh & 0x1F) << 11 | (((sh >> 5) & 1) << 1) | mb_field(n),
    );
}

fn asr_i(out: &mut EncOut, d: u8, a: u8, n: u32) {
    // sradi d,a,n
    word(out, 0x7C00_0674 | (a as u32) << 21 | (d as u32) << 16 | (n & 0x1F) << 11 | (((n >> 5) & 1) << 1));
}

fn sign_extend(out: &mut EncOut, d: u8, a: u8, bits: u32) {
    let base = if bits <= 8 {
        0x7C00_0774 // extsb
    } else if bits <= 16 {
        0x7C00_0734 // extsh
    } else {
        0x7C00_07B4 // extsw
    };
    word(out, base | (a as u32) << 21 | (d as u32) << 16);
}

/// Materialize `v` into `d`: `li` for a signed 16-bit value,
/// `lis+addi` for a signed 32-bit value, else the 64-bit
/// lis/ori/sldi/oris/ori chain.
fn const64(v: u64, d: u8, out: &mut EncOut) {
    let signed = v as i64;
    if (-32768..=32767).contains(&signed) {
        word(out, 0x3800_0000 | (d as u32) << 21 | (v as u32 & 0xFFFF)); // li
        return;
    }
    if (-(1i64 << 31)..=(1i64 << 31) - 1).contains(&signed) {
        // `addi` sign-extends its 16-bit field, so the high half is
        // adjusted by 0x8000 (`@ha` semantics).
        let hi = (((signed + 0x8000) >> 16) & 0xFFFF) as u32;
        let lo = (v & 0xFFFF) as u32;
        word(out, 0x3C00_0000 | (d as u32) << 21 | hi); // lis
        word(out, 0x3800_0000 | (d as u32) << 21 | (d as u32) << 16 | lo); // addi
        return;
    }
    let hi = ((v >> 48) & 0xFFFF) as u32;
    let mid = ((v >> 32) & 0xFFFF) as u32;
    let h = ((v >> 16) & 0xFFFF) as u32;
    let lo = (v & 0xFFFF) as u32;
    word(out, 0x3C00_0000 | (d as u32) << 21 | hi); // lis
    word(out, 0x6000_0000 | (d as u32) << 21 | (d as u32) << 16 | mid); // ori
    shl_i(out, d, d, 32);
    word(out, 0x6400_0000 | (d as u32) << 21 | (d as u32) << 16 | h); // oris
    word(out, 0x6000_0000 | (d as u32) << 21 | (d as u32) << 16 | lo); // ori
}

/// Add a signed immediate, using r11 for values outside the 16-bit form.
fn add_imm(out: &mut EncOut, d: u8, a: u8, imm: i64) {
    if (-32768..=32767).contains(&imm) {
        word(out, 0x3800_0000 | (d as u32) << 21 | (a as u32) << 16 | (imm as u32 & 0xFFFF));
        return;
    }
    const32_signed(imm, regs::SCRATCH, out);
    add_rr(out, d, a, regs::SCRATCH);
}

fn sub_imm(out: &mut EncOut, d: u8, a: u8, imm: i64) {
    if (-32767..=32768).contains(&imm) {
        // -32768 would need `addi +32768`, outside the 16-bit form.
        let neg = -imm;
        word(out, 0x3800_0000 | (d as u32) << 21 | (a as u32) << 16 | (neg as u32 & 0xFFFF));
        return;
    }
    const32_signed(imm, regs::SCRATCH, out);
    word(out, 0x7C00_0050 | (d as u32) << 21 | (regs::SCRATCH as u32) << 16 | (a as u32) << 11);
}

fn const32_signed(v: i64, d: u8, out: &mut EncOut) {
    let v = v as i32;
    let hi = (((v + 0x8000) >> 16) & 0xFFFF) as u32;
    let lo = (v as u32) & 0xFFFF;
    word(out, 0x3C00_0000 | (d as u32) << 21 | hi);
    word(out, 0x3800_0000 | (d as u32) << 21 | (d as u32) << 16 | lo);
}

fn mem_base(m: &crate::machine::MemOperand) -> u8 {
    match m.base {
        Some(Reg::P(p)) => p.hw,
        Some(other) => panic!("glcc native backend: unresolved memory base {other:?}"),
        None => panic!("glcc native backend: memory operand without base"),
    }
}

fn vx3(out: &mut EncOut, base: u32, d: u8, a: u8, b: u8) {
    word(out, base | (d as u32) << 21 | (a as u32) << 16 | (b as u32) << 11);
}

fn vx3m(inst: &MInst, out: &mut EncOut, base: u32) {
    let (d, a, b) = (ops_reg(inst, 0), ops_reg(inst, 1), ops_reg(inst, 2));
    vx3(out, base, d, a, b);
}

fn vmx_load_store(out: &mut EncOut, rt: u8, m: &crate::machine::MemOperand, is_store: bool) {
    assert!(m.index.is_none() && m.sym.is_none(), "glcc native backend: vmx spill addressing");
    let base = mem_base(m);
    let addr = if m.disp == 0 {
        base
    } else {
        add_imm(out, regs::SCRATCH, base, m.disp);
        regs::SCRATCH
    };
    let opcode = if is_store { 0x7C00_01CE } else { 0x7C00_00CE };
    word(out, opcode | (rt as u32) << 21 | (addr as u32) << 11);
}

fn load_store(out: &mut EncOut, rt: u8, m: &crate::machine::MemOperand, width: Width, float: bool, is_store: bool) {
    assert!(m.index.is_none(), "glcc native backend: indexed load/store not supported");
    assert!(m.sym.is_none(), "glcc native backend: symbolic load/store not supported");
    let base = mem_base(m);
    let ds = matches!(width, Width::W64) && !float;
    if (-32768..=32767).contains(&m.disp) && (!ds || m.disp % 4 == 0) {
        let base_word = match (width, float, is_store) {
            (Width::W8, false, false) => 0x8800_0000,  // lbz
            (Width::W8, false, true) => 0x9800_0000,   // stb
            (Width::W16, false, false) => 0xA000_0000, // lhz
            (Width::W16, false, true) => 0xB000_0000,  // sth
            (Width::W32, false, false) => 0x8000_0000, // lwz
            (Width::W32, false, true) => 0x9000_0000,  // stw
            (Width::W64, false, false) => 0xE800_0000, // ld
            (Width::W64, false, true) => 0xF800_0000,  // std
            (Width::W32, true, false) => 0xC000_0000,  // lfs
            (Width::W32, true, true) => 0xD000_0000,   // stfs
            (Width::W64, true, false) => 0xC800_0000,  // lfd
            (Width::W64, true, true) => 0xD800_0000,   // stfd
            (w, f, s) => panic!("glcc native backend: load/store width {w:?} float {f} store {s}"),
        };
        word(out, base_word | (rt as u32) << 21 | (base as u32) << 16 | (m.disp as u32 & 0xFFFF));
    } else {
        add_imm(out, regs::SCRATCH, base, m.disp);
        load_store(
            out,
            rt,
            &crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::SCRATCH))),
                index: None,
                scale: 0,
                disp: 0,
                sym: None,
            },
            width,
            float,
            is_store,
        );
    }
}

fn load_disp(out: &mut EncOut, base_word: u32, rt: u8, base: u8, disp: i64) {
    assert!((-32768..=32767).contains(&disp));
    word(out, base_word | (rt as u32) << 21 | (base as u32) << 16 | (disp as u32 & 0xFFFF));
}

fn store_disp(out: &mut EncOut, base_word: u32, rt: u8, base: u8, disp: i64) {
    load_disp(out, base_word, rt, base, disp);
}

/// Address of the target-private 8-byte scratch slot, returned in r11.
/// The slot sits just below the saved callee registers: layout reserves
/// the saved-callee area plus the extra 8 bytes dedicated to this
/// scratch under the frame pointer.
fn scratch_addr(f: &MFunction, out: &mut EncOut, flavor: Flavor) -> u8 {
    // Callee saves start at fp-16 on ELFv1 and fp-24 on Xenon
    // (below its saved-LR and old-fp slots).
    let base = if flavor == Flavor::Xenon { 24 } else { 16 };
    let disp = -(base + f.frame.saved_callee_bytes as i64);
    add_imm(out, regs::SCRATCH, regs::R31, disp);
    regs::SCRATCH
}

fn move_encoded(f: &MFunction, inst: &MInst, out: &mut EncOut) {
    let (dst, src) = match (&inst.ops[0], &inst.ops[1]) {
        (Operand::Reg(d), Operand::Reg(s)) => (*d, *s),
        other => panic!("glcc native backend: MOVE operands {other:?}"),
    };
    match (dst, src) {
        (Reg::P(d), Reg::P(s)) if d == s => {}
        (Reg::P(d), Reg::P(s)) if d.class == crate::machine::RegClass::Vec => {
            word(out, 0xFC00_0090 | (d.hw as u32) << 21 | (s.hw as u32) << 11);
        }
        (Reg::P(d), Reg::P(s)) if d.class == crate::machine::RegClass::Vmx => {
            word(out, 0x1000_0484 | (d.hw as u32) << 21 | (s.hw as u32) << 16 | (s.hw as u32) << 11);
        }
        (Reg::P(d), Reg::P(s)) => mr(out, d.hw, s.hw),
        (Reg::P(d), Reg::Spill(s)) => {
            let m = fp_spill(f, s);
            if d.class == crate::machine::RegClass::Vmx {
                vmx_load_store(out, d.hw, &m, false);
            } else if d.class == crate::machine::RegClass::Vec {
                load_store(out, d.hw, &m, Width::W64, true, false);
            } else {
                load_store(out, d.hw, &m, Width::W64, false, false);
            }
        }
        (Reg::Spill(s), Reg::P(src)) => {
            let m = fp_spill(f, s);
            if src.class == crate::machine::RegClass::Vmx {
                vmx_load_store(out, src.hw, &m, true);
            } else if src.class == crate::machine::RegClass::Vec {
                load_store(out, src.hw, &m, Width::W64, true, true);
            } else {
                load_store(out, src.hw, &m, Width::W64, false, true);
            }
        }
        _ => panic!("glcc native backend: unresolved MOVE operand ({dst:?}, {src:?})"),
    }
}

fn fp_spill(f: &MFunction, slot: u32) -> crate::machine::MemOperand {
    let index = f.frame.spill_start as usize + slot as usize;
    let off = -(f.frame.slots[index].offset as i64);
    crate::machine::MemOperand {
        base: Some(Reg::P(PReg::gpr(regs::R31))),
        index: None,
        scale: 0,
        disp: off,
        sym: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::TargetIsa;
    use crate::machine::{BranchInfo, MFunction, OpId};

    fn f() -> MFunction {
        MFunction {
            name: "t".into(),
            local: true,
            weak: false,
            blocks: vec![Default::default()],
            frame: Default::default(),
            num_vregs: 0,
            vreg_class: Vec::new(),
            value_slots: Vec::new(),
            personality: None,
            eh_type_table: Vec::new(),
            refptrs: Vec::new(),
        }
    }

    fn g(hw: u8) -> Operand {
        Operand::Reg(Reg::P(PReg::gpr(hw)))
    }
    fn v(hw: u8) -> Operand {
        Operand::Reg(Reg::P(PReg::vec(hw)))
    }
    fn x(hw: u8) -> Operand {
        Operand::Reg(Reg::P(PReg::vmx(hw)))
    }
    fn imm(i: i64) -> Operand {
        Operand::Imm(i)
    }
    fn mem(base: u8, disp: i64) -> Operand {
        Operand::Mem(crate::machine::MemOperand {
            base: Some(Reg::P(PReg::gpr(base))),
            index: None,
            scale: 0,
            disp,
            sym: None,
        })
    }
    fn m(op: Op, width: Width, ops: Vec<Operand>) -> MInst {
        MInst::new(super::super::tables::op_id(op), width, ops)
    }
    fn enc1(inst: MInst) -> Vec<u32> {
        let f = f();
        let mut out = EncOut::new();
        encode(&f, &inst, &mut out, Flavor::Linux);
        out.bytes.as_chunks::<4>().0.iter().map(|c| u32::from_be_bytes(*c)).collect()
    }
    fn expect(words: &[u32], expected: &[u32]) {
        assert_eq!(words, expected, "encoding mismatch");
    }

    #[test]
    fn integer_words() {
        expect(&enc1(m(Op::MovRR, Width::W64, vec![g(3), g(4)])), &[0x7C83_2378]);
        expect(&enc1(m(Op::Const64, Width::W64, vec![g(3), imm(42)])), &[0x3860_002A]);
        expect(&enc1(m(Op::AddI, Width::W64, vec![g(3), g(4), imm(42)])), &[0x3864_002A]);
        expect(&enc1(m(Op::AddRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C64_2A14]);
        expect(&enc1(m(Op::SubRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C65_2050]);
        expect(&enc1(m(Op::MulRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C64_29D2]);
        expect(&enc1(m(Op::AndRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2838]);
        expect(&enc1(m(Op::OrRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2B78]);
        expect(&enc1(m(Op::EorRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2A78]);
        expect(&enc1(m(Op::Not, Width::W64, vec![g(3), g(4)])), &[0x7C83_20F8]);
        expect(&enc1(m(Op::Neg, Width::W64, vec![g(3), g(4)])), &[0x7C64_00D0]);
        // cntlzd/popcntb r3, r4 (verified against clang's assembler).
        expect(&enc1(m(Op::Cntlzd, Width::W64, vec![g(3), g(4)])), &[0x7C83_0074]);
        expect(&enc1(m(Op::Popcntb, Width::W64, vec![g(3), g(4)])), &[0x7C83_00F4]);
    }

    #[test]
    fn shifts_and_extends() {
        expect(&enc1(m(Op::ShlRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2836]);
        expect(&enc1(m(Op::LshrRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2C36]);
        expect(&enc1(m(Op::AshrRR, Width::W64, vec![g(3), g(4), g(5)])), &[0x7C83_2E34]);
        expect(&enc1(m(Op::ShlI, Width::W64, vec![g(3), g(4), imm(32)])), &[0x7883_07C6]);
        expect(&enc1(m(Op::LshrI, Width::W64, vec![g(3), g(4), imm(32)])), &[0x7883_0022]);
        // srdi rotates by 64-n: only n=32 coincides with a naive SH=n.
        expect(&enc1(m(Op::LshrI, Width::W64, vec![g(3), g(4), imm(1)])), &[0x7883_F842]);
        expect(&enc1(m(Op::LshrI, Width::W64, vec![g(3), g(4), imm(2)])), &[0x7883_F082]);
        expect(&enc1(m(Op::LshrI, Width::W64, vec![g(3), g(4), imm(63)])), &[0x7883_0FE0]);
        expect(&enc1(m(Op::AsrI, Width::W64, vec![g(3), g(4), imm(32)])), &[0x7C83_0676]);
        expect(&enc1(m(Op::Zrldi, Width::W64, vec![g(3), g(4), imm(48)])), &[0x7883_0420]);
        expect(&enc1(m(Op::Sxtb, Width::W64, vec![g(3), g(4)])), &[0x7C83_0774]);
        expect(&enc1(m(Op::Sxth, Width::W64, vec![g(3), g(4)])), &[0x7C83_0734]);
        expect(&enc1(m(Op::Sxtw, Width::W64, vec![g(3), g(4)])), &[0x7C83_07B4]);
    }

    #[test]
    fn constants_use_adjusted_high_half() {
        expect(&enc1(m(Op::Const64, Width::W64, vec![g(24), imm(65535)])), &[0x3F00_0001, 0x3B18_FFFF]);
        expect(&enc1(m(Op::Const64, Width::W64, vec![g(3), imm(0x1234_5678)])), &[0x3C60_1234, 0x3863_5678]);
        // 64-bit chain.
        expect(
            &enc1(m(Op::Const64, Width::W64, vec![g(3), imm(0x1234_5678_9ABC_DEF0u64 as i64)])),
            &[0x3C60_1234, 0x6063_5678, 0x7863_07C6, 0x6463_9ABC, 0x6063_DEF0],
        );
    }

    #[test]
    fn compares_and_csets() {
        expect(&enc1(m(Op::Cmp, Width::W64, vec![g(3), g(4)])), &[0x7C23_2000]);
        expect(&enc1(m(Op::Cmpl, Width::W64, vec![g(3), g(4)])), &[0x7C23_2040]);
        expect(&enc1(m(Op::Cmp, Width::W32, vec![g(3), g(4)])), &[0x7C03_2000]);
        expect(&enc1(m(Op::Cmpl, Width::W32, vec![g(3), g(4)])), &[0x7C03_2040]);
        expect(&enc1(m(Op::Cset, Width::W32, vec![g(3), imm(0)])), &[0x7C00_0026, 0x5403_0FFE]);
    }

    #[test]
    fn loads_and_stores() {
        expect(&enc1(m(Op::Load, Width::W64, vec![g(3), mem(4, 8)])), &[0xE864_0008]);
        expect(&enc1(m(Op::Load, Width::W32, vec![g(3), mem(4, 8)])), &[0x8064_0008]);
        expect(&enc1(m(Op::Load, Width::W16, vec![g(3), mem(4, 8)])), &[0xA064_0008]);
        expect(&enc1(m(Op::Load, Width::W8, vec![g(3), mem(4, 8)])), &[0x8864_0008]);
        expect(&enc1(m(Op::Store, Width::W64, vec![g(3), mem(4, 8)])), &[0xF864_0008]);
        expect(&enc1(m(Op::FLoad, Width::W64, vec![v(1), mem(4, 8)])), &[0xC824_0008]);
        expect(&enc1(m(Op::FStore, Width::W64, vec![v(1), mem(4, 8)])), &[0xD824_0008]);
    }

    #[test]
    fn float_words() {
        expect(&enc1(m(Op::FAddRR, Width::W64, vec![v(1), v(2), v(3)])), &[0xFC22_182A]);
        expect(&enc1(m(Op::FSubRR, Width::W64, vec![v(1), v(2), v(3)])), &[0xFC22_1828]);
        expect(&enc1(m(Op::FMulRR, Width::W64, vec![v(1), v(2), v(3)])), &[0xFC22_00F2]);
        expect(&enc1(m(Op::FDivRR, Width::W64, vec![v(1), v(2), v(3)])), &[0xFC22_1824]);
        expect(&enc1(m(Op::FCmp, Width::W64, vec![v(1), v(2)])), &[0xFC01_1000]);
    }

    #[test]
    fn branches_patch_in_place() {
        expect(
            &enc1({
                let mut i = m(Op::BCond, Width::W64, vec![imm(0)]);
                i.branch = Some(BranchInfo {
                    targets: smallvec::smallvec![1, 2],
                    args: vec![smallvec::smallvec![], smallvec::smallvec![]],
                });
                i
            }),
            &[0x4080_0008, 0x4800_0000, 0x4800_0000],
        );
        let word_at = |t: &[u8]| u32::from_be_bytes(t[0..4].try_into().unwrap());
        let mut text = vec![0u8; 4];
        text.copy_from_slice(&0x4800_0000u32.to_be_bytes());
        super::super::PPC64_ISA.patch_branch_field(&mut text, 0, 0x100 - 4);
        assert_eq!(word_at(&text), 0x4800_0100);
        text.copy_from_slice(&0x4800_0000u32.to_be_bytes());
        super::super::PPC64_ISA.patch_branch_field(&mut text, 0, -8 - 4);
        assert_eq!(word_at(&text), 0x4BFF_FFF8);
    }

    fn enc1_ps3(inst: MInst) -> Vec<u32> {
        let f = f();
        let mut out = EncOut::new();
        encode(&f, &inst, &mut out, Flavor::Ps3);
        out.bytes.as_chunks::<4>().0.iter().map(|c| u32::from_be_bytes(*c)).collect()
    }

    #[test]
    fn ps3_indirect_call_words() {
        // std r2,40(r1); mr r11,r9; lwz r12,0(r11); mtctr r12; bctrl;
        // ld r2,40(r1)
        expect(
            &enc1_ps3(m(Op::Blr, Width::W64, vec![g(9)])),
            &[0xF841_0028, 0x7D2B_4B78, 0x818B_0000, 0x7D89_03A6, 0x4E80_0421, 0xE841_0028],
        );
        // Linux ELFv1: std r2,40(r1); mr r11,r9; ld r12,0(r11);
        // ld r2,8(r11); ld r11,16(r11); mtctr r12; bctrl; ld r2,40(r1)
        expect(
            &enc1(m(Op::Blr, Width::W64, vec![g(9)])),
            &[0xF841_0028, 0x7D2B_4B78, 0xE92B_0000, 0xE84B_0008, 0xE96B_0010, 0x7D29_03A6, 0x4E80_0421, 0xE841_0028],
        );
    }

    fn enc1_xenon(inst: MInst) -> Vec<u32> {
        let f = f();
        let mut out = EncOut::new();
        encode(&f, &inst, &mut out, Flavor::Xenon);
        out.bytes.as_chunks::<4>().0.iter().map(|c| u32::from_be_bytes(*c)).collect()
    }

    #[test]
    fn xenon_indirect_call_words() {
        // MSVC Xenon: function pointers are plain code addresses, so
        // an indirect call is just mtctr + bctrl (no descriptor
        // loads, no TOC save/restore weld).
        expect(&enc1_xenon(m(Op::Blr, Width::W64, vec![g(9)])), &[0x7D29_03A6, 0x4E80_0421]);
    }

    #[test]
    fn vmx_words() {
        // Words harvested from ppu-lv2-as output for (v3, v4, v5, v6).
        expect(&enc1(m(Op::VLoad, Width::W128, vec![x(3), mem(4, 0)])), &[0x7C60_20CE]);
        expect(&enc1(m(Op::VStore, Width::W128, vec![x(3), mem(4, 0)])), &[0x7C60_21CE]);
        expect(&enc1(m(Op::VLvsl, Width::W128, vec![x(3), g(4)])), &[0x7C60_200C]);
        expect(&enc1(m(Op::VMovRR, Width::W128, vec![x(3), x(4), x(5)])), &[0x1064_2C84]);
        expect(&enc1(m(Op::VAddI, Width::W32, vec![x(3), x(4), x(5)])), &[0x1064_2880]);
        expect(&enc1(m(Op::VAddI, Width::W8, vec![x(3), x(4), x(5)])), &[0x1064_2800]);
        expect(&enc1(m(Op::VSubI, Width::W16, vec![x(3), x(4), x(5)])), &[0x1064_2C40]);
        expect(&enc1(m(Op::VFAdd, Width::W32, vec![x(3), x(4), x(5)])), &[0x1064_280A]);
        expect(&enc1(m(Op::VFSub, Width::W32, vec![x(3), x(4), x(5)])), &[0x1064_284A]);
        // Cell VMX has no vmulfp: vxor-zero then vmaddfp vd,va,vb,v0.
        expect(&enc1(m(Op::VFMul, Width::W32, vec![x(3), x(4), x(5)])), &[0x1000_04C4, 0x1064_016E]);
        expect(&enc1(m(Op::VCmpGtU, Width::W32, vec![x(3), x(4), x(5)])), &[0x1064_2A86]);
        expect(&enc1(m(Op::VCmpGtS, Width::W8, vec![x(3), x(4), x(5)])), &[0x1064_2B06]);
        expect(&enc1(m(Op::VCmpEq, Width::W16, vec![x(3), x(4), x(5)])), &[0x1064_2846]);
        expect(&enc1(m(Op::VCmpGtF, Width::W32, vec![x(3), x(4), x(5)])), &[0x1064_2AC6]);
        expect(&enc1(m(Op::VSel, Width::W128, vec![x(3), x(4), x(5), x(6)])), &[0x1064_29AA]);
        expect(&enc1(m(Op::VPerm, Width::W128, vec![x(3), x(4), x(5), x(6)])), &[0x1064_29AB]);
        expect(&enc1(m(Op::VSplat, Width::W32, vec![x(3), g(4)])), &[0x1062_228C]);
        expect(&enc1(m(Op::VSplat, Width::W8, vec![x(3), g(4)])), &[0x1060_220C]);
        expect(&enc1(m(Op::VSplatI, Width::W32, vec![x(3), imm(-1)])), &[0x107F_038C]);
        expect(&enc1(m(Op::VShl, Width::W16, vec![x(3), x(4), x(5)])), &[0x1064_2944]);
        expect(&enc1(m(Op::VSra, Width::W8, vec![x(3), x(4), x(5)])), &[0x1064_2B04]);
    }

    #[test]
    fn pseudo_ops() {
        expect(&enc1(MInst::new(OpId::RET, Width::W64, vec![])), &[0x4E80_0020]);
        expect(&enc1(MInst::new(OpId::UNREACHABLE, Width::W64, vec![])), &[0x7FE0_0008]);
        expect(&enc1(m(Op::MfLr, Width::W64, vec![g(0)])), &[0x7C08_02A6]);
        expect(&enc1(m(Op::MtLr, Width::W64, vec![g(0)])), &[0x7C08_03A6]);
    }
}
