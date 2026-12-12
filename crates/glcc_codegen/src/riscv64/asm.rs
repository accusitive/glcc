//! RISC-V inline-asm selection: plan the block, emit operand setup,
//! one `OpId::ASM` pseudo-instruction (rendered with the allocated
//! registers and assembled by glasm post-RA), and the output stores.
//! Mirrors `aarch64/asm.rs`; fragment relocations map by glasm's ELF
//! `r_type`, and RELAX markers are dropped (the linker relaxes the
//! paired reloc on its own).

use glcc_mir::{Function, Inst, InstKind};

use crate::isa::RelocReq;
use crate::machine::{MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, value_width};

use super::tables::{Op, op_id};

/// Placeholder target for fragment-local label relocations; the
/// object writer replaces it with a synthesized local symbol.
const FRAG_LOCAL: &str = "<glcc-frag-local>";

/// Resolve a template symbol name against the module's function,
/// global, and extern tables (in that order).
fn find_module_sym(module: &glcc_mir::Module, name: &str) -> Option<crate::machine::SymTarget> {
    if let Some(i) = module.funcs.iter().position(|f| f.name == name) {
        return Some(crate::machine::SymTarget::Func(glcc_mir::Func::from_usize(i)));
    }
    if let Some(i) = module.globals.iter().position(|g| g.name == name) {
        return Some(crate::machine::SymTarget::Global(glcc_mir::Global::from_usize(i)));
    }
    if let Some(i) = module.externs.iter().position(|e| e.name == name) {
        return Some(crate::machine::SymTarget::Extern(glcc_mir::Extern::from_usize(i)));
    }
    None
}

/// Map a glasm fragment relocation to the object writer's kind.
/// `r_type` is authoritative; the size/pc-rel fallback only covers
/// shapes with a single candidate kind.
fn rv_reloc_kind(rel: &crate::asm::FragmentReloc) -> Option<crate::machine::RelocKind> {
    use crate::machine::RelocKind as K;
    // ELF R_RISCV_* numbers (see <elf.h>).
    Some(match rel.r_type {
        19 => K::RvCallPlt,
        17 => K::RvJal,
        16 => K::RvBranch,
        23 => K::RvPcrelHi20,
        24 => K::RvPcrelLo12I,
        20 => K::RvGotHi20,
        21 => K::RvTlsGotHi20,
        26 => K::RvHi20,
        27 => K::RvLo12I,
        28 => K::RvLo12S,
        44 => K::RvRvcBranch,
        45 => K::RvRvcJal,
        57 => K::Rv32Pcrel,
        1 => K::Abs32,
        2 => K::Abs64,
        51 => return None, // R_RISCV_RELAX marker: not a real field
        0 => match (rel.pcrel, rel.size) {
            (true, 4) => K::RvJal,
            (false, 8) => K::Abs64,
            (false, 4) => K::Abs32,
            (p, sz) => panic!("glcc native backend: inline asm symbol field (pcrel={p}, size={sz}) is not supported on riscv64"),
        },
        other => panic!("glcc native backend: inline asm relocation type {other} is not supported on riscv64"),
    })
}

/// Inline asm: plan the block, emit operand setup, one `OpId::ASM`
/// pseudo-instruction (rendered with the allocated registers and
/// assembled by glasm post-RA), and the output stores. An `asm
/// goto`'s selector rides the MIR result; the following `Switch`
/// dispatches on it.
pub(super) fn select_asm(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::InlineAsm { block } = &mir.insts[inst].kind else { unreachable!() };
    let outputs = block.outputs as usize;
    let is_goto = !block.labels.is_empty();
    let unique = crate::asm::next_site();

    let plan = crate::asm::plan_riscv64(block, mir, sel.module);

    // Probe: render the template with stand-in registers (real pregs
    // where a constraint pins one) and let glasm reject anything it
    // cannot encode — before any emission, with a diagnostic naming
    // the failure. The post-RA render draws from the same registers
    // the allocator may choose, so a passing probe guarantees the
    // encode-time render assembles too.
    let probe_of = |i: usize| plan.slots[i].pin.unwrap_or(PReg::gpr(9));
    let (sym_relocs, side_sections, text_symbols) = match crate::asm::blob_riscv64(&block.template, &plan.slots, &block.labels, block.is_basic, is_goto, unique, &probe_of) {
        Ok((_, relocs, sides, text_symbols)) => {
            let resolve_one = |rel: &crate::asm::FragmentReloc| -> Option<(crate::machine::AsmSymReloc, crate::machine::SymOperand)> {
                let local = rel
                    .local
                    .clone()
                    .or_else(|| rel.sym.strip_prefix("<section ").and_then(|s| s.strip_suffix('>')).map(|s| (s.to_string(), 0)));
                let reloc = rv_reloc_kind(rel)?;
                if let Some(local) = local {
                    return Some((
                        crate::machine::AsmSymReloc {
                            offset: rel.offset,
                            size: rel.size,
                            pcrel: rel.pcrel,
                            addend: rel.addend,
                            local: Some(local),
                            sym: rel.sym.clone(),
                        },
                        crate::machine::SymOperand {
                            target: crate::machine::SymTarget::Named(FRAG_LOCAL),
                            reloc,
                            addend: 0,
                        },
                    ));
                }
                let target = find_module_sym(sel.module, &rel.sym).unwrap_or_else(|| crate::machine::SymTarget::Named(Box::leak(rel.sym.clone().into_boxed_str())));
                Some((
                    crate::machine::AsmSymReloc {
                        offset: rel.offset,
                        size: rel.size,
                        pcrel: rel.pcrel,
                        addend: rel.addend,
                        local: None,
                        sym: rel.sym.clone(),
                    },
                    crate::machine::SymOperand { target, reloc, addend: 0 },
                ))
            };
            let resolved = relocs.iter().filter_map(resolve_one).collect();
            let sides = sides
                .into_iter()
                .map(|s| crate::machine::AsmSideSection {
                    name: s.name.clone(),
                    write: s.write,
                    exec: s.exec,
                    nobits: s.nobits,
                    data: s.data.clone(),
                    relocs: s.relocs.iter().filter_map(resolve_one).collect(),
                    symbols: s
                        .symbols
                        .iter()
                        .map(|sym| crate::machine::AsmSideSymbol {
                            name: sym.name.clone(),
                            value: sym.value,
                            global: sym.global,
                            weak: sym.weak,
                        })
                        .collect(),
                })
                .collect();
            let text_symbols: Vec<crate::machine::AsmSideSymbol> = text_symbols
                .into_iter()
                .map(|sym| crate::machine::AsmSideSymbol {
                    name: sym.name.clone(),
                    value: sym.value,
                    global: sym.global,
                    weak: sym.weak,
                })
                .collect();
            (resolved, sides, text_symbols)
        }
        Err(reason) => panic!(
            "glcc native backend: inline asm cannot be lowered: {reason}
TEMPLATE:
{}",
            block.template
        ),
    };

    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::smallvec![];
    let mut slot_vregs: Vec<Option<crate::machine::VReg>> = vec![None; plan.slots.len()];
    for i in 0..plan.slots.len() {
        let slot = plan.slots[i].clone();
        match &slot.kind {
            crate::machine::AsmSlotKind::Imm(_) | crate::machine::AsmSlotKind::SymImm { .. } => {}
            crate::machine::AsmSlotKind::Mem => {
                let v = sel.value_vreg(mir, block.operands[i].value);
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
                slot_vregs[i] = Some(v);
            }
            crate::machine::AsmSlotKind::Sel => {
                let v = sel.alloc_vreg();
                ops.push(Operand::Reg(Reg::V(v)));
                slot_vregs[i] = Some(v);
            }
            // A tied input has no RA operand; it renders the target
            // output's register.
            crate::machine::AsmSlotKind::Reg if slot.rides.is_some() => {}
            crate::machine::AsmSlotKind::Reg if slot.is_use && slot.is_def => {
                // A read-modify-write output (`+`, or a `=` tied to an
                // input): the template reads the current value's
                // register and writes the output to the same register
                // (the def carries the shared pin).
                let read_side = if block.operands[i].constraint.starts_with('+') {
                    let w = sel.alloc_vreg();
                    let mem = sel.mem_of(mir, block.operands[i].value);
                    sel.emit(MInst::new(
                        op_id(Op::Load),
                        value_width(&block.operands[i].ty),
                        smallvec::smallvec![Operand::Reg(Reg::V(w)), Operand::Mem(mem)],
                    ));
                    w
                } else {
                    let tied = block
                        .operands
                        .iter()
                        .skip(outputs)
                        .find(|op| op.tie == Some(i as u32))
                        .expect("read-modify-write output without `+` or a tied input");
                    let src = sel.value_vreg(mir, tied.value);
                    // See x64/asm.rs: a tied input whose width differs
                    // from its output gets a short-lived full-width
                    // copy so the pinned register actually receives it.
                    let scalar = |ty: &glcc_mir::Ty| matches!(ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Ptr { .. } | glcc_mir::Ty::Bool);
                    if scalar(&tied.ty) && scalar(&block.operands[i].ty) && value_width(&tied.ty) != value_width(&block.operands[i].ty) {
                        let w = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            OpId::MOVE,
                            value_width(&tied.ty),
                            smallvec::smallvec![Operand::Reg(Reg::V(w)), Operand::Reg(Reg::V(src))],
                        ));
                        w
                    } else {
                        src
                    }
                };
                // For `+`, the load above wrote into a fresh vreg
                // nothing else reads: reuse it as the def too, so
                // the pair is one vreg the allocator must keep in
                // the pinned register (a separate def vreg with a
                // Reuse tie can be allocated elsewhere, and the
                // template's write to the pinned register is then
                // never read back — __sbi_ecall's "+r"(a1)).
                let d = if block.operands[i].constraint.starts_with('+') { read_side } else { sel.alloc_vreg() };
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(read_side), pin),
                    None => Operand::Reg(Reg::V(read_side)),
                });
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(d), pin),
                    None => Operand::Reg(Reg::V(d)),
                });
                slot_vregs[i] = Some(d);
            }
            crate::machine::AsmSlotKind::Reg if slot.is_def => {
                // A plain `=` output.
                let v = sel.alloc_vreg();
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
                slot_vregs[i] = Some(v);
            }
            crate::machine::AsmSlotKind::Reg => {
                // A plain input: its value's own vreg is the operand
                // (pinned to the constraint's register when named).
                let v = sel.value_vreg(mir, block.operands[i].value);
                ops.push(match slot.pin {
                    Some(pin) => Operand::FixedReg(Reg::V(v), pin),
                    None => Operand::Reg(Reg::V(v)),
                });
            }
        }
    }

    // A tied input whose target is a memory output: the input value
    // is stored into the location the template reads.
    for operand in block.operands.iter().skip(outputs) {
        let Some(tie) = operand.tie else { continue };
        let target = tie as usize;
        if !matches!(plan.slots[target].kind, crate::machine::AsmSlotKind::Mem) {
            continue;
        }
        let src = sel.value_vreg(mir, operand.value);
        let mem = sel.mem_of(mir, block.operands[target].value);
        sel.emit(MInst::new(
            op_id(Op::Store),
            value_width(&block.operands[target].ty),
            smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
        ));
    }

    let reg_outputs: Vec<usize> = (0..outputs).filter(|&i| matches!(plan.slots[i].kind, crate::machine::AsmSlotKind::Reg)).collect();

    let mut asm_inst = MInst::new(OpId::ASM, Width::W64, ops);
    asm_inst.asm = Some(Box::new(crate::machine::AsmBlob {
        template: block.template.clone(),
        slots: plan.slots,
        clobbers: plan.clobbers,
        labels: block.labels.clone(),
        unique,
        is_basic: block.is_basic,
        is_goto,
        sym_relocs,
        side_sections,
        text_symbols,
        func_name: mir.name.clone(),
    }));
    sel.emit(asm_inst);

    for i in reg_outputs {
        let v = slot_vregs[i].expect("register output has a vreg");
        let mem = sel.mem_of(mir, block.operands[i].value);
        sel.emit(MInst::new(
            op_id(Op::Store),
            value_width(&block.operands[i].ty),
            smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)],
        ));
    }

    if is_goto {
        let result = mir.insts[inst].result.expect("asm goto has a selector result");
        let sel_vreg = slot_vregs.last().copied().flatten().expect("selector vreg");
        sel.set_reg(result, sel_vreg);
    }
}

#[cfg(feature = "inline-asm")]
pub(super) fn encode_asm(inst: &MInst, out: &mut crate::isa::EncOut) {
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
    let (bytes, relocs, sides, text_symbols) = crate::asm::blob_riscv64(&blob.template, &blob.slots, &blob.labels, blob.is_basic, blob.is_goto, blob.unique, &|i: usize| preg_of(blob, inst, i))
        .unwrap_or_else(|reason| panic!("glcc native backend: inline asm encoding failed: {reason}"));
    // Drop R_RISCV_RELAX markers (selection filtered them too).
    let relocs: Vec<_> = relocs.into_iter().filter(|r| r.r_type != 51).collect();
    let sides: Vec<_> = sides
        .into_iter()
        .map(|mut s| {
            s.relocs.retain(|r| r.r_type != 51);
            s
        })
        .collect();
    out.bytes.extend_from_slice(&bytes);
    // The probe at selection time used stand-in registers,
    // whose identities do not change AArch64 encodings'
    // lengths, but re-pair offsets with symbols resolved
    // at selection time all the same (the fresh offsets
    // are authoritative).
    assert_eq!(relocs.len(), blob.sym_relocs.len());
    for (rel, (resolved, symop)) in relocs.iter().zip(&blob.sym_relocs) {
        // The probe rendered with stand-in registers may have
        // compressed differently than the real allocation (RISC-V
        // compression depends on register numbers): the fresh
        // encode-time relocation type is authoritative for the kind.
        let mut symop = symop.clone();
        if let Some(kind) = rv_reloc_kind(rel) {
            symop.reloc = kind;
        }
        out.relocs.push(RelocReq {
            at: rel.offset,
            size: rel.size,
            pcrel: rel.pcrel,
            addend: rel.addend,
            local: crate::asm::reloc_local(rel).or_else(|| resolved.local.clone()),
            sym: symop,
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
                        let mut symop = symop.clone();
                        if let Some(kind) = rv_reloc_kind(&rel) {
                            symop.reloc = kind;
                        }
                        (
                            crate::machine::AsmSymReloc {
                                offset: rel.offset,
                                size: rel.size,
                                pcrel: rel.pcrel,
                                addend: rel.addend,
                                local: crate::asm::reloc_local(&rel).or_else(|| resolved.local.clone()),
                                sym: resolved.sym.clone(),
                            },
                            symop,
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

#[cfg(not(feature = "inline-asm"))]
pub(super) fn encode_asm(_inst: &MInst, _out: &mut crate::isa::EncOut) {
    panic!("glcc native backend: inline asm is disabled in this build (glcc_codegen `inline-asm` feature)");
}
